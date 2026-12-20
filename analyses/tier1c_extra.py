"""
tier1c_extra.py
===============
Two small additions: FAISS float vs. binary assignment, and a label-free stopping rule.

 (1) run_flat_vs_binary(): implementation-matched speedup from binarization
     ALONE. Same library (FAISS), same top-1 search API, same N, k, D and
     threads: IndexFlatL2.search on float32 vs IndexBinaryFlat.search on bits.
     (Also reports our fused popcount kernel against both.)

 (2) run_stoprule(): the label-free stopping rule, applied PER CELL.
     From the float-mean partition (submitted path), float centroids are built
     once (as boundary rescoring does), then points are reassigned in blocks
     of increasing margin; after each block its flip rate (fraction of points
     whose cluster changed) is observed -- no labels, no extra pass. Stop at
     the first block whose flip rate < eps. Reports the stopping rho and the
     NMI gap vs float (float NMI of the same seeds from t1_per_seed.csv).

    load_harness()
    exec(open('tier1c_extra.py').read())
    run_flat_vs_binary()          # ~2-5 min
    run_stoprule()                # ~5-15 min (20 cells x 8 seeds, float-mean only)
"""
import os
import math
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import normalized_mutual_info_score as _NMI

STOP_EPS = (0.005, 0.01, 0.02)
STOP_BLOCK = 0.05                     # block = 5% of N
STOP_T = 16
FLAT_GRID = [(11314, 384, 20), (11314, 1024, 20), (7452, 1024, 12),
             (9995, 768, 87), (9995, 1024, 87),
             (1_000_000, 1024, 20), (1_000_000, 1024, 100),
             (1_000_000, 1024, 500)]


def _tmin(fn, reps):
    fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


# ---------------------------------------------------------------------------
def run_flat_vs_binary(grid=FLAT_GRID, reps=5, seed=0):
    import faiss
    import numba
    nthr = numba.get_num_threads()
    faiss.omp_set_num_threads(nthr)
    warmup()
    rng = np.random.default_rng(seed)
    rows = []
    for (N, D, k) in grid:
        X = rng.standard_normal((N, D), dtype=np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        packed = np.ascontiguousarray(np.packbits(X > 0, axis=1))
        pw = packed.view(np.uint64)
        idx = rng.choice(N, k, replace=False)
        C = np.ascontiguousarray(X[idx])
        cb = np.ascontiguousarray(packed[idx])
        r = reps if N <= 100_000 else 3
        fi = faiss.IndexFlatL2(D)
        fi.add(C)
        bi = faiss.IndexBinaryFlat(D)
        bi.add(cb)
        t_float = _tmin(lambda: fi.search(X, 1), r)
        t_bin = _tmin(lambda: bi.search(packed, 1), r)
        t_ours = _tmin(lambda: assign_pc64(pw, cb.view(np.uint64)), r)
        rows.append(dict(N=N, D=D, k=k, threads=nthr,
                         faiss_float_s=t_float, faiss_binary_s=t_bin,
                         ours_s=t_ours,
                         faissbin_over_faissfloat=t_float / t_bin,
                         ours_over_faissfloat=t_float / t_ours))
        print(f"N={N:>9,} D={D:4} k={k:3} | FAISS float {1e3*t_float:9.2f} ms"
              f"  FAISS binary {1e3*t_bin:9.2f} ms  ours {1e3*t_ours:8.2f} ms"
              f" | binarization alone (FAISS/FAISS) {t_float/t_bin:6.2f}x")
        del X, packed
    df = pd.DataFrame(rows)
    df.to_csv("t1c_flat_vs_binary.csv", index=False)
    r1 = df.faissbin_over_faissfloat
    txt = (f"Implementation-matched (FAISS vs FAISS, top-1 search, threads={nthr}):"
           f"\n  binary search is {r1.min():.2f}-{r1.max():.2f}x faster than float "
           f"search (median {r1.median():.2f}x)"
           f"\n  real-cell shapes only (N<=11314): {r1[df.N <= 20000].min():.2f}-"
           f"{r1[df.N <= 20000].max():.2f}x;  large N: {r1[df.N > 20000].min():.2f}-"
           f"{r1[df.N > 20000].max():.2f}x")
    print("\n" + txt)
    open("t1c_flat_digest.txt", "w").write(txt)
    return df


# ---------------------------------------------------------------------------
def _float_nmi_table(path="t1_per_seed.csv"):
    P = pd.read_csv(path)
    F = P[P.variant == "Float"][["model", "dataset", "seed", "NMI"]]
    return {(r.model, r.dataset, int(r.seed)): r.NMI for r in F.itertuples()}


def run_stoprule(cells="all", seeds=None, eps_list=STOP_EPS,
                 block=STOP_BLOCK, T=STOP_T):
    if cells == "all":
        cells = [(m, d) for d in ALL_DATASETS for m in ALL_MODELS]
    seeds = [int(s) for s in (seeds or SEEDS)]
    fl = _float_nmi_table()
    warmup()
    rows = []
    t_all = time.perf_counter()
    for (mo, ds) in cells:
        d = load_dataset(ds)
        labels = np.asarray(d["labels"])
        K, N = d["n_classes"], len(d["docs"])
        emb = load_embeddings(mo, ds, N)
        if emb is None:
            continue
        emb = emb.astype(np.float32)
        D = emb.shape[1]
        bits = ((emb - emb.mean(axis=0, keepdims=True)) > 0).astype(np.uint8)
        packed = np.ascontiguousarray(np.packbits(bits, axis=1))
        pw = packed.view(np.uint64)
        B = max(1, int(round(block * N)))
        for s in seeds:
            if (mo, ds, s) not in fl:
                continue
            a_fm, m_fm = floatmean_turbo(packed, pw, bits, K, D, s, T)
            Cf = np.zeros((K, D), np.float32)
            for c in range(K):
                msk = a_fm == c
                if msk.any():
                    Cf[c] = emb[msk].mean(axis=0)
            c_sq = (Cf * Cf).sum(axis=1)
            order = np.argsort(m_fm, kind="stable")
            cur = a_fm.copy()
            flip_rates, snapshots = [], []
            for b0 in range(0, N, B):
                ib = order[b0:b0 + B]
                new = (c_sq[None, :] - 2.0 * emb[ib] @ Cf.T).argmin(axis=1)
                flip_rates.append(float(np.mean(new != cur[ib])))
                cur[ib] = new
                snapshots.append(cur.copy() if b0 + B < N else cur)
            for eps in eps_list:
                stop = next((i for i, f in enumerate(flip_rates) if f < eps),
                            len(flip_rates) - 1)
                a_stop = snapshots[stop]
                rho_stop = min(1.0, (stop + 1) * B / N)
                nmi = _NMI(labels, a_stop)
                f_nmi = fl[(mo, ds, s)]
                rows.append(dict(model=mo, dataset=ds, seed=s, eps=eps,
                                 rho_stop=rho_stop, NMI=nmi, float_NMI=f_nmi,
                                 diff=nmi - f_nmi,
                                 gap_pct=100 * (nmi - f_nmi) / f_nmi))
        print(f"  {mo:15} {ds:24} done ({time.perf_counter() - t_all:.0f}s)")
        del emb, bits, packed
    R = pd.DataFrame(rows)
    R.to_csv("t1c_stoprule.csv", index=False)

    lines = [f"Label-free stopping rule, applied per cell ({block:.0%} blocks, "
             f"{len(seeds)} seeds, flip rate observed while rescoring):"]
    for eps, g in R.groupby("eps"):
        cell = g.groupby(["model", "dataset"]).agg(
            rho=("rho_stop", "median"), gap=("gap_pct", "mean"),
            diff=("diff", "mean"))
        lines.append(
            f"  eps={eps:.3f}: stopping rho per cell {cell.rho.min():.2f}-"
            f"{cell.rho.max():.2f} (median {cell.rho.median():.2f}); median NMI "
            f"gap {cell.gap.median():+.2f}%; cells with |mean diff|<0.01: "
            f"{int((cell['diff'].abs() < 0.01).sum())}/{len(cell)}")
    lines.append("  (fixed rho=0.25 reference from Tier-1, same seeds: median "
                 "gap -0.55%)")
    txt = "\n".join(lines)
    print("\n" + txt)
    open("t1c_stop_digest.txt", "w").write(txt)
    return R
