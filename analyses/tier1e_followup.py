"""
tier1e_followup.py
==================
Follow-up checks: final-pass convergence and fixed-seed timing.

 (A) trace_nonconverged(): the runs whose exact final pass did not reach a
     Lloyd fixed point within 20 polishing iterations (t1_diag.csv,
     polish_converged == False). Re-run them with up to 500 polishing
     iterations, logging per iteration: points changed, objective, and whether
     an assignment repeats (a cycle). Reports: converged later (at which
     iteration) or cycling (period, points involved), and the NMI at the
     20-iteration cap vs. at the end.
 (B) fixed_seed_timing(): per cell, one fixed seed, R repeated timed runs
     (after an untimed warm run) of Float, FAISS-float, Bit-maj, FAISS-binary,
     and Float-mean + rescore. Reports per-cell median / min / max / CV and
     per-cell speedups from medians.

    load_harness()
    exec(open('tier1e_followup.py').read())
    trace_nonconverged()     # -> t1e_trace.csv
    fixed_seed_timing()      # -> t1e_timing.csv
    # both write t1e_digest.txt (appended)
"""
import os
import time
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score as _NMI

T1E_T = 16
T1E_RHO = 0.25


def _say(s, store=[]):
    print(s)
    with open("t1e_digest.txt", "a") as fh:
        fh.write(s + "\n")


def _prep(model, dataset):
    d = load_dataset(dataset)
    labels = np.asarray(d["labels"])
    K, N = d["n_classes"], len(d["docs"])
    emb = load_embeddings(model, dataset, N).astype(np.float32)
    bits = ((emb - emb.mean(axis=0, keepdims=True)) > 0).astype(np.uint8)
    packed = np.ascontiguousarray(np.packbits(bits, axis=1))
    return dict(labels=labels, K=K, N=N, emb=emb, bits=bits, packed=packed,
                pw=packed.view(np.uint64), D=emb.shape[1])


def _h(a):
    return hashlib.md5(a.tobytes()).hexdigest()


# ------------------------------------------------------------------- (A)
def _trace_one(P, seed, max_polish=500, cap=20):
    """Mirror of the submitted float-mean loop (shortlist T=16), then exact
    polishing with full logging, for EVERY init of this seed."""
    rng = np.random.default_rng(seed)
    packed, pw, bits, K, D = P["packed"], P["pw"], P["bits"], P["K"], P["D"]
    N, B = bits.shape[0], D // 8
    use_sl = T1E_T < K
    out = []
    for ini in range(N_INIT):
        centers = binary_kmeanspp(pw, K, rng)
        a, _ = assign_pc64(pw, np.ascontiguousarray(packed[centers]).view(np.uint64))
        S, cnt = build_sums(bits, a, K)
        for _ in range(MAX_ITER):
            C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
            for c in np.nonzero(cnt == 0)[0]:
                C[c] = 2.0 * bits[rng.integers(0, N)].astype(np.float32) - 1.0
            luts = build_luts(C, B)
            c_sq = (C * C).sum(axis=1).astype(np.float32)
            if use_sl:
                cb = np.ascontiguousarray(np.packbits((C > 0).astype(np.uint8), axis=1))
                a_new, _, _ = lut_shortlist(packed, pw, cb.view(np.uint64), luts,
                                            c_sq, np.float32(D), T1E_T)
            else:
                a_new, _, _ = lut_full(packed, luts, c_sq, np.float32(D))
            nch = delta_update(bits, a, a_new, S, cnt)
            a = a_new
            if nch == 0:
                break
        cur = a.copy()
        seen = {_h(cur): 0}
        changes, objs = [], []
        a_cap, status, period = cur.copy(), "cap", None
        for it in range(1, max_polish + 1):
            C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
            luts = build_luts(C, B)
            c_sq = (C * C).sum(axis=1).astype(np.float32)
            a_fin, dvec, _ = lut_full(packed, luts, c_sq, np.float32(D))
            objs.append(float(dvec.sum()))
            n = delta_update(bits, cur, a_fin, S, cnt)
            changes.append(int(n))
            if it == cap:
                a_cap = a_fin.copy()
            if n == 0:
                status = "converged"
                break
            hh = _h(a_fin)
            if hh in seen:
                status, period = "cycle", it - seen[hh]
                cur = a_fin
                break
            seen[hh] = it
            cur = a_fin
        if len(changes) <= cap:
            continue                       # this init converged within the cap
        a_end = cur if status != "converged" else a_fin
        out.append(dict(init=ini, status=status, iters=len(changes),
                        period=period, changes_last5=changes[-5:],
                        changes_at_20=changes[cap - 1],
                        obj_monotone=bool(np.all(np.diff(objs) <= 1e-3)),
                        obj_rel_drop_after_20=(objs[cap - 1] - objs[-1]) / objs[cap - 1],
                        nmi_cap20=_NMI(P["labels"], a_cap),
                        nmi_end=_NMI(P["labels"], a_end)))
    return out


def trace_nonconverged(pairs=None, max_polish=500, cap=20):
    if pairs is None:
        G = pd.read_csv("t1_diag.csv")
        G = G[~G.polish_converged.astype(bool)]
        pairs = list(zip(G.model, G.dataset, G.seed))
    warmup()
    _say(f"\n[A] NON-CONVERGED POLISH RUNS: {len(pairs)} (cell, seed) pairs; "
         f"re-traced with up to {max_polish} exact iterations")
    rows = []
    cache = {}
    for (mo, ds, s) in pairs:
        if (mo, ds) not in cache:
            cache = {(mo, ds): _prep(mo, ds)}
        for r in _trace_one(cache[(mo, ds)], int(s), max_polish, cap):
            rows.append(dict(model=mo, dataset=ds, seed=s, **r))
            _say(f"  {mo:15} {ds:24} seed {s} init {r['init']}: {r['status']:9} "
                 f"after {r['iters']} iters (period {r['period']}); "
                 f"points changed at iter 20: {r['changes_at_20']}, last: "
                 f"{r['changes_last5']}; objective monotone {r['obj_monotone']} "
                 f"(further drop {100*r['obj_rel_drop_after_20']:.4f}%); "
                 f"NMI cap20 {r['nmi_cap20']:.4f} -> end {r['nmi_end']:.4f}")
    T = pd.DataFrame(rows)
    T.to_csv("t1e_trace.csv", index=False)
    if len(T):
        _say(f"  SUMMARY: {int((T.status == 'converged').sum())} converged later "
             f"(median {T[T.status=='converged'].iters.median() if (T.status=='converged').any() else 'n/a'} iters), "
             f"{int((T.status == 'cycle').sum())} cycle, {int((T.status == 'cap').sum())} still at cap; "
             f"points changed at iter 20: median {T.changes_at_20.median():.0f} "
             f"(max {T.changes_at_20.max()}); |NMI end - cap20| max "
             f"{(T.nmi_end - T.nmi_cap20).abs().max():.5f}")
    return T


# ------------------------------------------------------------------- (B)
def fixed_seed_timing(cells="all", repeats=5, seed=None):
    if cells == "all":
        cells = [(m, d) for d in ALL_DATASETS for m in ALL_MODELS]
    seed = int(seed if seed is not None else SEEDS[0])
    warmup()

    def fm_rs(P):
        a, m = floatmean_turbo(P["packed"], P["pw"], P["bits"], P["K"], P["D"],
                               seed, T1E_T)
        return boundary_rescore(P["emb"], a, m, T1E_RHO, P["K"])

    methods = {
        "Float": lambda P: float_kmeans(P["emb"], P["K"], seed),
        "Bit-maj": lambda P: bitmaj_turbo(P["packed"], P["pw"], P["bits"],
                                          P["K"], seed),
        "Rescore(0.25)": fm_rs,
    }
    if FAISS_OK:
        methods["FAISS-float"] = lambda P: faiss_float_kmeans(P["emb"], P["K"], seed)
        methods["FAISS-binary"] = lambda P: faiss_binary_bitmaj(
            P["packed"], P["bits"], P["K"], P["D"], seed)
    rows = []
    t_all = time.perf_counter()
    for (mo, ds) in cells:
        P = _prep(mo, ds)
        for name, fn in methods.items():
            fn(P)                                   # untimed warm run
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                fn(P)
                ts.append(time.perf_counter() - t0)
            ts = np.array(ts)
            rows.append(dict(model=mo, dataset=ds, method=name, seed=seed,
                             median_s=np.median(ts), min_s=ts.min(),
                             max_s=ts.max(), cv=ts.std(ddof=1) / ts.mean()))
        print(f"  {mo:15} {ds:24} timed ({time.perf_counter() - t_all:.0f}s)")
        del P
    R = pd.DataFrame(rows)
    R.to_csv("t1e_timing.csv", index=False)
    W = R.pivot_table(index=["model", "dataset"], columns="method",
                      values="median_s")
    _say(f"\n[B] FIXED-SEED REPEATED TIMING (seed {seed}, {repeats} timed repeats "
         f"after a warm run; per-cell medians)")
    for mname in W.columns:
        cvs = R[R.method == mname].cv
        _say(f"  {mname:14} median time {W[mname].min():.3f}-{W[mname].max():.3f}s "
             f"(median {W[mname].median():.3f}s); run-to-run CV median "
             f"{cvs.median():.3f}, max {cvs.max():.3f}")
    for mname in ["Bit-maj", "Rescore(0.25)", "FAISS-binary", "FAISS-float"]:
        if mname in W:
            sp = W["Float"] / W[mname]
            _say(f"  speedup vs Float, {mname:14}: {sp.min():.2f}-{sp.max():.2f}x "
                 f"(median {sp.median():.2f}x)")
    if "FAISS-binary" in W:
        sp = W["FAISS-binary"] / W["Bit-maj"]
        _say(f"  Bit-maj vs FAISS-binary: {sp.min():.2f}-{sp.max():.2f}x "
             f"(median {sp.median():.2f}x)")
    return R
