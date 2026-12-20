"""
tier1_ablation.py
=================
Tier-1 analyses on the CACHED real embeddings (same 20 cells, same
pipeline). Load AFTER the consolidated harness:

    exec(open('priorwork_baselines.py').read())
    exec(open('tier1_ablation.py').read())
    run_tier1(cells="all")          # resumable: re-run continues where it stopped
    summarize_tier1()               # digest + summary CSVs (can be re-run alone)

WHAT IS RUN (per cell, per seed)
--------------------------------
Core, on N_SEEDS_TOST seeds (original 8 + new ones, for TOST power):
  Float, FAISS-float, Bit-maj, Float-mean, Rescore-margin(0.25)
  -- identical code paths to the submitted results (sanity-checked below).

Ablations / correctness, on the ORIGINAL 8 seeds:
  Selection ablation from the SAME float-mean partition at rho=0.25:
    Rescore-random(0.25)      random 25% instead of the lowest-margin 25%
    Rescore-full(1.00)        one full float reassignment of every point
    Rescore-margin-iter       margin set re-solved until assignments stop changing
  Decomposition baselines:
    BitMaj+Rescore(0.25)      bit-majority partition + Hamming-margin rescoring
    Float-sub25+assign        float K-Means on a random 25% subsample, rest assigned
  Correctness checks:
    *-fixedinit               k-means++ weights ~ Hamming (= sq. Euclidean / 4),
                              not Hamming^2 as in the submitted binary_kmeanspp
    *-consistent              exact final pass iterated to a Lloyd fixed point
    *-corrected               both fixes together
  Diagnostics: fraction of points whose exact final assignment differs from the
  last shortlisted iteration; polish iterations; rounds for the iterated rescore;
  flip analysis (how many of the points that change under a FULL float
  reassignment fall inside the lowest-margin 25%).

Metrics: NMI, ARI, float-space SSE (sum of squared distances to the float
centroids of the returned partition), wall-clock seconds (one timed run per
seed after Numba warmup -- the same protocol as the submitted real-data tables).

Outputs: t1_per_seed.csv, t1_diag.csv, t1_flips.csv  (appended per cell)
         t1_summary.csv, t1_pairs.csv, t1_digest.txt (from summarize_tier1)
"""
import os
import math
import time
import gc
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (normalized_mutual_info_score as _NMI,
                             adjusted_rand_score as _ARI)
from numba import njit, prange

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
T1_RHO = 0.25
T1_SHORTLIST_T = 16
T1_DELTA = 0.01                 # same pre-specified margin as Tier 0
N_SEEDS_TOST = 32               # core methods
N_SEEDS_ABL = 8                 # ablations = the original 8 seeds
EXTRA_SEED_META = 2027          # source of the additional seeds
T1_OUT = "t1_per_seed.csv"
T1_DIAG = "t1_diag.csv"
T1_FLIPS = "t1_flips.csv"
T1_POLISH_MAX = 20
T1_ITER_MAX = 20

V_FLOAT = "Float"
V_FF = "FAISS-float"
V_BM = "Bit-maj"
V_FM = "Float-mean"
V_RS = "Rescore-margin(0.25)"
CORE = [V_FLOAT, V_FF, V_BM, V_FM, V_RS]


def t1_seeds(n):
    """Original 8 SEEDS first (so results reproduce), then distinct extras."""
    base = [int(s) for s in SEEDS]
    if n <= len(base):
        return base[:n]
    rng = np.random.default_rng(EXTRA_SEED_META)
    extra = []
    while len(base) + len(extra) < n:
        s = int(rng.integers(0, 2**31))
        if s not in base and s not in extra:
            extra.append(s)
    return base + extra


# ---------------------------------------------------------------------------
# Kernels / helpers
# ---------------------------------------------------------------------------
@njit(parallel=True)
def hamming_top2(pw, cw):
    """Best and second-best Hamming distance to binary centroids."""
    N, W = pw.shape
    k = cw.shape[0]
    a = np.empty(N, np.int64)
    d1 = np.empty(N, np.int64)
    d2 = np.empty(N, np.int64)
    for i in prange(N):
        b1 = np.int64(1 << 30)
        b2 = np.int64(1 << 30)
        bj = 0
        for j in range(k):
            d = np.uint64(0)
            for w in range(W):
                d += pc64(pw[i, w] ^ cw[j, w])
            di = np.int64(d)
            if di < b1:
                b2 = b1
                b1 = di
                bj = j
            elif di < b2:
                b2 = di
        a[i] = bj
        d1[i] = b1
        d2[i] = b2
    return a, d1, d2


def binary_kmeanspp_fixed(pw, k, rng):
    """Standard k-means++ for +-1 points: weights ~ Hamming (= sq. Euclid/4).
    Same RNG call pattern as the submitted binary_kmeanspp."""
    N = pw.shape[0]
    idx0 = int(rng.integers(0, N))
    centers = [idx0]
    min_d = hamming_row64(pw, pw[idx0]).astype(np.float64)
    for _ in range(k - 1):
        probs = min_d + 1e-9
        probs /= probs.sum()
        nxt = int(rng.choice(N, p=probs))
        centers.append(nxt)
        min_d = np.minimum(min_d, hamming_row64(pw, pw[nxt]).astype(np.float64))
    return np.array(centers)


def _init(init):
    return binary_kmeanspp if init == "orig" else binary_kmeanspp_fixed


def bitmaj_v2(packed, pw, bits, k, seed, init="orig"):
    """bitmaj_turbo with a selectable initializer (orig = submitted)."""
    rng = np.random.default_rng(seed)
    N = bits.shape[0]
    best_in, best_a = None, None
    for _ in range(N_INIT):
        centers = _init(init)(pw, k, rng)
        cw = np.ascontiguousarray(packed[centers]).view(np.uint64)
        a, bd = assign_pc64(pw, cw)
        S, cnt = build_sums(bits, a, k)
        for _ in range(MAX_ITER):
            rnd_idx = rng.integers(0, N, k)
            cb = majority_pack(S, cnt, bits, rnd_idx)
            cw = np.ascontiguousarray(cb).view(np.uint64)
            a_new, bd = assign_pc64(pw, cw)
            nch = delta_update(bits, a, a_new, S, cnt)
            a = a_new
            if nch == 0:
                break
        inertia = float(bd.sum())
        if best_in is None or inertia < best_in:
            best_in, best_a = inertia, a
    return best_a


def floatmean_v2(packed, pw, bits, k, D, seed, shortlist_T=None, init="orig"):
    """Mirror of floatmean_turbo. Returns BOTH the submitted final pass
    ('orig': one exact pass, no centroid update) and a 'consistent' final pass
    (exact passes iterated to a Lloyd fixed point), each with its own best-init
    selection, plus diagnostics."""
    rng = np.random.default_rng(seed)
    N = bits.shape[0]
    B = D // 8
    use_sl = shortlist_T is not None and shortlist_T < k
    best = {"orig": [None, None, None, None], "cons": [None, None, None, None]}
    t_polish = 0.0
    for _ in range(N_INIT):
        centers = _init(init)(pw, k, rng)
        a, _ = assign_pc64(
            pw, np.ascontiguousarray(packed[centers]).view(np.uint64))
        S, cnt = build_sums(bits, a, k)
        for _ in range(MAX_ITER):
            C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
            for c in np.nonzero(cnt == 0)[0]:
                C[c] = 2.0 * bits[rng.integers(0, N)].astype(np.float32) - 1.0
            luts = build_luts(C, B)
            c_sq = (C * C).sum(axis=1).astype(np.float32)
            if use_sl:
                cb = np.ascontiguousarray(
                    np.packbits((C > 0).astype(np.uint8), axis=1))
                a_new, _, _ = lut_shortlist(packed, pw, cb.view(np.uint64),
                                            luts, c_sq, np.float32(D),
                                            shortlist_T)
            else:
                a_new, _, _ = lut_full(packed, luts, c_sq, np.float32(D))
            nch = delta_update(bits, a, a_new, S, cnt)
            a = a_new
            if nch == 0:
                break
        a_cur = a.copy()                         # S, cnt consistent with a_cur
        n_pol = 0
        first = None
        while True:
            C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
            luts = build_luts(C, B)
            c_sq = (C * C).sum(axis=1).astype(np.float32)
            a_fin, dvec, m = lut_full(packed, luts, c_sq, np.float32(D))
            if first is None:                    # == submitted final pass
                first = (a_fin.copy(), m.copy(), float(dvec.sum()),
                         float(np.mean(a_fin != a_cur)))
                tp0 = time.perf_counter()
            nch = delta_update(bits, a_cur, a_fin, S, cnt)
            if nch == 0 or n_pol >= T1_POLISH_MAX:
                break
            a_cur = a_fin
            n_pol += 1
        t_polish += time.perf_counter() - tp0
        a0, m0, in0, chg0 = first
        if best["orig"][0] is None or in0 < best["orig"][2]:
            best["orig"] = [a0, m0, in0, dict(frac_final_changed=chg0)]
        in1 = float(dvec.sum())
        if best["cons"][0] is None or in1 < best["cons"][2]:
            best["cons"] = [a_fin.copy(), m.copy(), in1,
                            dict(polish_iters=n_pol,
                                 polish_converged=bool(nch == 0))]
    best["t_polish"] = t_polish
    return best


def rescore_idx(emb, assign, idx, k):
    """Reassign rows `idx` in float against float centroids of `assign`
    (identical arithmetic to the submitted boundary_rescore)."""
    N, D = emb.shape
    Cf = np.zeros((k, D), dtype=np.float32)
    for c in range(k):
        mask = assign == c
        if mask.sum() > 0:
            Cf[c] = emb[mask].mean(axis=0)
    out = assign.copy()
    Xa = emb[idx]
    x_sq = (Xa * Xa).sum(axis=1)
    c_sq = (Cf * Cf).sum(axis=1)
    out[idx] = (x_sq[:, None] + c_sq[None, :] - 2.0 * Xa @ Cf.T).argmin(axis=1)
    return out


def margin_idx(margins, rho):
    n_res = int(rho * len(margins))
    return np.argpartition(margins, n_res - 1)[:n_res]


def rescore_iter(emb, assign, idx, k, max_rounds=T1_ITER_MAX):
    cur = assign
    for r in range(1, max_rounds + 1):
        new = rescore_idx(emb, cur, idx, k)
        if np.array_equal(new, cur):
            return new, r - 1
        cur = new
    return cur, max_rounds


def float_assign(emb, C):
    c_sq = (C * C).sum(axis=1)
    return (c_sq[None, :] - 2.0 * emb @ C.T).argmin(axis=1)


def centroids_of(emb, a, k):
    C = np.zeros((k, emb.shape[1]), dtype=np.float32)
    for c in range(k):
        m = a == c
        if m.any():
            C[c] = emb[m].mean(axis=0)
    return C


def sse_float(emb, a):
    tot = 0.0
    for c in np.unique(a):
        X = emb[a == c]
        tot += float(((X - X.mean(axis=0)) ** 2).sum())
    return tot


def _t1_warm():
    b = np.random.default_rng(0).integers(0, 2, (64, 64)).astype(np.uint8)
    p = np.ascontiguousarray(np.packbits(b, axis=1))
    _ = hamming_top2(p.view(np.uint64), np.ascontiguousarray(p[:3]).view(np.uint64))


# ---------------------------------------------------------------------------
# Main loop (resumable, appends per cell)
# ---------------------------------------------------------------------------
def _done_cells():
    if not os.path.exists(T1_OUT):
        return set()
    d = pd.read_csv(T1_OUT, usecols=["model", "dataset"])
    return set(map(tuple, d.drop_duplicates().to_numpy()))


def _append(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", index=False, header=not os.path.exists(path))


def run_tier1(cells="all", n_tost=N_SEEDS_TOST, n_abl=N_SEEDS_ABL,
              shortlist_T=T1_SHORTLIST_T, rho=T1_RHO):
    if cells == "all":
        cells = [(m, d) for d in ALL_DATASETS for m in ALL_MODELS]
    elif cells is None:
        cells = CELLS_5
    seeds = t1_seeds(n_tost)
    abl_seeds = set(seeds[:n_abl])
    print("Warming up Numba kernels...")
    warmup()
    _t1_warm()
    print(f"Tier-1: {len(cells)} cells | core seeds n={len(seeds)} | "
          f"ablation seeds n={len(abl_seeds)} | rho={rho} T={shortlist_T} | "
          f"faiss={FAISS_OK}")
    done = _done_cells()
    t_all = time.perf_counter()
    sanity_done = False

    for ci, (model, dataset) in enumerate(cells, 1):
        if (model, dataset) in done:
            print(f"[{ci}/{len(cells)}] {model}/{dataset}  already done, skip")
            continue
        d = load_dataset(dataset)
        labels = np.asarray(d["labels"])
        K, N = d["n_classes"], len(d["docs"])
        emb = load_embeddings(model, dataset, N)
        if emb is None:
            print(f"[SKIP] {model}/{dataset}")
            continue
        emb = emb.astype(np.float32)
        D = emb.shape[1]
        emb_c = emb - emb.mean(axis=0, keepdims=True)
        bits = (emb_c > 0).astype(np.uint8)
        packed = np.ascontiguousarray(np.packbits(bits, axis=1))
        pw = packed.view(np.uint64)
        print(f"\n[{ci}/{len(cells)}] {model}/{dataset} N={N} D={D} K={K} "
              f"(elapsed {time.perf_counter() - t_all:.0f}s)")

        rows, diag, flips = [], [], []

        def rec(v, s, a, t):
            rows.append(dict(model=model, dataset=dataset, variant=v,
                             seed=s, NMI=_NMI(labels, a), ARI=_ARI(labels, a),
                             SSE=sse_float(emb, a), time_s=round(t, 4)))

        for si, s in enumerate(seeds):
            # ---------------- core (identical to submitted) ----------------
            t0 = time.perf_counter()
            a_f = float_kmeans(emb, K, s)
            rec(V_FLOAT, s, a_f, time.perf_counter() - t0)
            if FAISS_OK:
                t0 = time.perf_counter()
                rec(V_FF, s, faiss_float_kmeans(emb, K, s),
                    time.perf_counter() - t0)
            t0 = time.perf_counter()
            a_bm = bitmaj_turbo(packed, pw, bits, K, s)
            t_bm = time.perf_counter() - t0
            rec(V_BM, s, a_bm, t_bm)

            t0 = time.perf_counter()
            fm = floatmean_v2(packed, pw, bits, K, D, s, shortlist_T, "orig")
            t_fm_all = time.perf_counter() - t0
            t_fm = t_fm_all - fm["t_polish"]       # == submitted code path
            a_fm, m_fm, _, dg = fm["orig"]
            rec(V_FM, s, a_fm, t_fm)
            t0 = time.perf_counter()
            a_rs = boundary_rescore(emb, a_fm, m_fm, rho, K)
            t_rs = time.perf_counter() - t0
            rec(V_RS, s, a_rs, t_fm + t_rs)

            if not sanity_done:                  # v2 must equal submitted
                a_ref, m_ref = floatmean_turbo(packed, pw, bits, K, D, s,
                                               shortlist_T)
                ok = np.array_equal(a_ref, a_fm) and np.allclose(m_ref, m_fm)
                print(f"    sanity: floatmean_v2(orig) == floatmean_turbo: "
                      f"{'MATCH' if ok else '!! MISMATCH !!'}")
                sanity_done = True

            if s not in abl_seeds:
                continue
            # ---------------- selection ablation ----------------
            n_res = int(rho * N)
            idx_m = margin_idx(m_fm, rho)
            rng_r = np.random.default_rng(s + 1)
            idx_r = rng_r.choice(N, n_res, replace=False)
            t0 = time.perf_counter()
            a_rr = rescore_idx(emb, a_fm, idx_r, K)
            t1 = time.perf_counter()
            a_full = rescore_idx(emb, a_fm, np.arange(N), K)
            t2 = time.perf_counter()
            a_it, rounds = rescore_iter(emb, a_fm, idx_m, K)
            t3 = time.perf_counter()
            rec("Rescore-random(0.25)", s, a_rr, t_fm + (t1 - t0))
            rec("Rescore-full(1.00)", s, a_full, t_fm + (t2 - t1))
            rec("Rescore-margin-iter", s, a_it, t_fm + (t3 - t2))

            # flip analysis: where do the points that move under FULL
            # reassignment sit in the margin ranking?
            moved = a_full != a_fm
            rank = np.empty(N, np.int64)
            rank[np.argsort(m_fm, kind="stable")] = np.arange(N)
            dec = np.minimum(rank * 10 // N, 9)
            n_mv = int(moved.sum())
            frow = dict(model=model, dataset=dataset, seed=s, n_moved=n_mv,
                        frac_moved=n_mv / N,
                        moved_in_margin25=(float(moved[idx_m].sum()) / n_mv)
                        if n_mv else np.nan,
                        moved_in_random25=(float(moved[idx_r].sum()) / n_mv)
                        if n_mv else np.nan)
            for q in range(10):
                sel = dec == q
                frow[f"flip_rate_dec{q}"] = float(moved[sel].mean())
            flips.append(frow)

            # ---------------- decomposition baselines ----------------
            t0 = time.perf_counter()
            S_b, cnt_b = build_sums(bits, a_bm, K)
            cb = majority_pack(S_b, cnt_b, bits,
                               np.random.default_rng(s + 3).integers(0, N, K))
            a2, d1, d2 = hamming_top2(pw, np.ascontiguousarray(cb).view(np.uint64))
            a_bmr = boundary_rescore(emb, a2, (d2 - d1).astype(np.float64),
                                     rho, K)
            t_bmr = t_bm + (time.perf_counter() - t0)
            rec("BitMaj+Rescore(0.25)", s, a_bmr, t_bmr)

            t0 = time.perf_counter()
            sub = np.random.default_rng(s + 2).choice(N, n_res, replace=False)
            a_sub = float_kmeans(emb[sub], K, s)
            a_sa = float_assign(emb, centroids_of(emb[sub], a_sub, K))
            t_sa = time.perf_counter() - t0
            rec("Float-sub25+assign", s, a_sa, t_sa)

            # ---------------- correctness checks ----------------
            a_cn, m_cn, _, dgc = fm["cons"]
            t0 = time.perf_counter()
            a_rcn = boundary_rescore(emb, a_cn, m_cn, rho, K)
            t_rcn = time.perf_counter() - t0
            rec("Float-mean-consistent", s, a_cn, t_fm_all)
            rec("Rescore-consistent", s, a_rcn, t_fm_all + t_rcn)

            t0 = time.perf_counter()
            fx = floatmean_v2(packed, pw, bits, K, D, s, shortlist_T, "fixed")
            t_fx_all = time.perf_counter() - t0
            t_fx = t_fx_all - fx["t_polish"]
            a_fx, m_fx, _, _ = fx["orig"]
            a_fc, m_fc, _, dgx = fx["cons"]
            t0 = time.perf_counter()
            a_rfx = boundary_rescore(emb, a_fx, m_fx, rho, K)
            t1 = time.perf_counter()
            a_rfc = boundary_rescore(emb, a_fc, m_fc, rho, K)
            t2 = time.perf_counter()
            rec("Float-mean-fixedinit", s, a_fx, t_fx)
            rec("Rescore-fixedinit", s, a_rfx, t_fx + (t1 - t0))
            rec("Float-mean-corrected", s, a_fc, t_fx_all)
            rec("Rescore-corrected", s, a_rfc, t_fx_all + (t2 - t1))

            t0 = time.perf_counter()
            a_bfx = bitmaj_v2(packed, pw, bits, K, s, "fixed")
            rec("Bit-maj-fixedinit", s, a_bfx, time.perf_counter() - t0)

            diag.append(dict(model=model, dataset=dataset, seed=s,
                             frac_final_changed=dg["frac_final_changed"],
                             polish_iters=dgc["polish_iters"],
                             polish_converged=dgc["polish_converged"],
                             polish_iters_fixedinit=dgx["polish_iters"],
                             rescore_iter_rounds=rounds))
            print(f"    seed {s}: float={_NMI(labels, a_f):.3f} "
                  f"rescore={_NMI(labels, a_rs):.3f} "
                  f"random={_NMI(labels, a_rr):.3f} "
                  f"full={_NMI(labels, a_full):.3f} "
                  f"bm+rs={_NMI(labels, a_bmr):.3f} "
                  f"sub25={_NMI(labels, a_sa):.3f} "
                  f"final_changed={dg['frac_final_changed']:.4f}")

        _append(T1_OUT, rows)
        _append(T1_DIAG, diag)
        _append(T1_FLIPS, flips)
        print(f"    saved {len(rows)} rows "
              f"({time.perf_counter() - t_all:.0f}s total)")
        del emb, emb_c, bits, packed
        gc.collect()
    print(f"\nTier-1 run finished in {time.perf_counter() - t_all:.0f}s. "
          f"Now call summarize_tier1().")


# ---------------------------------------------------------------------------
# Summary / digest
# ---------------------------------------------------------------------------
def _paired(d, delta=T1_DELTA, alpha=0.05):
    d = np.asarray(d, float)
    n = len(d)
    m = float(d.mean())
    s = float(d.std(ddof=1)) if n > 1 else 0.0
    if n < 2 or s == 0.0:
        return dict(n=n, mean=m, lo=m, hi=m, p_t=1.0 if m == 0 else 0.0,
                    p_tost=0.0 if abs(m) < delta else 1.0)
    se = s / math.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    p_t = float(2 * stats.t.sf(abs(m / se), n - 1))
    p_tost = max(float(stats.t.sf((m + delta) / se, n - 1)),
                 float(stats.t.cdf((m - delta) / se, n - 1)))
    return dict(n=n, mean=m, lo=m - q * se, hi=m + q * se, p_t=p_t,
                p_tost=p_tost)


def _pair_vals(P, model, dataset, va, vb, col, seeds=None):
    a = P[(P.model == model) & (P.dataset == dataset) & (P.variant == va)]
    b = P[(P.model == model) & (P.dataset == dataset) & (P.variant == vb)]
    j = a[["seed", col]].merge(b[["seed", col]], on="seed", suffixes=("_a", "_b"))
    if seeds is not None:
        j = j[j.seed.isin(seeds)]
    return j[f"{col}_a"].to_numpy(float), j[f"{col}_b"].to_numpy(float)


def summarize_tier1(delta=T1_DELTA):
    P = pd.read_csv(T1_OUT)
    G = pd.read_csv(T1_DIAG) if os.path.exists(T1_DIAG) else None
    F = pd.read_csv(T1_FLIPS) if os.path.exists(T1_FLIPS) else None
    cells = list(map(tuple, P[["model", "dataset"]].drop_duplicates().to_numpy()))
    seeds8 = t1_seeds(N_SEEDS_ABL)
    out = []

    def say(s=""):
        print(s)
        out.append(s)

    # -------- per cell x variant summary vs Float --------
    rows = []
    for (mo, ds) in cells:
        c = P[(P.model == mo) & (P.dataset == ds)]
        f_t = c[c.variant == V_FLOAT].time_s.mean()
        for v in c.variant.unique():
            cv = c[c.variant == v]
            r = dict(model=mo, dataset=ds, variant=v, n=len(cv),
                     NMI_mean=cv.NMI.mean(), NMI_std=cv.NMI.std(ddof=1),
                     ARI_mean=cv.ARI.mean(), time_mean_s=cv.time_s.mean(),
                     speedup_vs_float=f_t / cv.time_s.mean())
            if v != V_FLOAT:
                x, f = _pair_vals(P, mo, ds, v, V_FLOAT, "NMI")
                st = _paired(x - f, delta)
                xs, fs = _pair_vals(P, mo, ds, v, V_FLOAT, "SSE")
                r.update(gap_pct=100 * ((x - f) / f).mean(), diff=st["mean"],
                         ci_lo=st["lo"], ci_hi=st["hi"], p_t=st["p_t"],
                         p_tost=st["p_tost"],
                         sse_ratio=float(np.mean(xs / fs)))
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv("t1_summary.csv", index=False)

    def med(v, col):
        s = S[S.variant == v][col]
        return s.median() if len(s) else np.nan

    say("=" * 76)
    say(f"TIER-1 DIGEST  ({len(cells)} cells; Delta={delta} abs NMI)")
    say("=" * 76)

    # -------- [A] TOST with more seeds --------
    say("\n[A] TOST vs Float with the extended seed set (core methods)")
    for v in [V_RS, V_FF, V_FM, V_BM]:
        for lab, sd in [("n=8 (original seeds)", seeds8), ("all seeds", None)]:
            eq = sig_w = sig_b = n_cells = 0
            ns = []
            for (mo, ds) in cells:
                x, f = _pair_vals(P, mo, ds, v, V_FLOAT, "NMI", sd)
                if len(x) < 2:
                    continue
                st = _paired(x - f, delta)
                n_cells += 1
                ns.append(len(x))
                eq += st["p_tost"] < 0.05
                sig_w += (st["p_t"] < 0.05) and st["mean"] < 0
                sig_b += (st["p_t"] < 0.05) and st["mean"] > 0
            if n_cells:
                say(f"  {v:22} {lab:22} n/cell={int(np.median(ns)):3d}  "
                    f"TOST-equivalent {eq:2d}/{n_cells}  "
                    f"sig.worse {sig_w}  sig.better {sig_b}")

    # -------- [B] selection ablation --------
    say("\n[B] SELECTION ABLATION (same float-mean partition, original seeds)")
    for v in [V_FM, V_RS, "Rescore-random(0.25)", "Rescore-full(1.00)",
              "Rescore-margin-iter"]:
        say(f"  {v:26} median gap vs float {med(v, 'gap_pct'):+.2f}%   "
            f"median speedup {med(v, 'speedup_vs_float'):.2f}x   "
            f"SSE ratio {med(v, 'sse_ratio'):.4f}")
    pair_rows = []

    def pair(va, vb, tag):
        ds_, wins, sig_a, sig_b = [], 0, 0, 0
        for (mo, ds) in cells:
            x, y = _pair_vals(P, mo, ds, va, vb, "NMI", seeds8)
            if len(x) < 2:
                continue
            st = _paired(x - y)
            ds_.append(st["mean"])
            wins += st["mean"] > 0
            sig_a += (st["p_t"] < 0.05) and st["mean"] > 0
            sig_b += (st["p_t"] < 0.05) and st["mean"] < 0
            pair_rows.append(dict(comparison=tag, model=mo, dataset=ds,
                                  mean_diff=st["mean"], ci_lo=st["lo"],
                                  ci_hi=st["hi"], p_t=st["p_t"]))
        if ds_:
            say(f"  {tag:44} median dNMI {np.median(ds_):+.4f}  "
                f"A>B in {wins}/{len(ds_)} cells  sig A>B {sig_a}  "
                f"sig B>A {sig_b}")

    pair(V_RS, "Rescore-random(0.25)", "margin vs random (A=margin)")
    pair("Rescore-full(1.00)", V_RS, "full reassign vs margin (A=full)")
    pair("Rescore-margin-iter", V_RS, "iterated vs single-pass (A=iter)")
    if F is not None and len(F):
        say(f"  points that MOVE under full float reassignment: median "
            f"{100 * F.frac_moved.median():.2f}% of N")
        say(f"  share of those inside the lowest-margin 25%: median "
            f"{100 * F.moved_in_margin25.median():.1f}%  "
            f"(random 25% captures {100 * F.moved_in_random25.median():.1f}%)")
        decs = [F[f"flip_rate_dec{q}"].median() for q in range(10)]
        say("  flip rate by margin decile (low->high): " +
            " ".join(f"{100 * x:.1f}" for x in decs) + "  (%)")

    # -------- [C] decomposition baselines --------
    say("\n[C] DECOMPOSITION BASELINES (original seeds)")
    for v in [V_BM, "BitMaj+Rescore(0.25)", V_FM, V_RS, "Float-sub25+assign"]:
        say(f"  {v:26} median gap {med(v, 'gap_pct'):+.2f}%   "
            f"median speedup {med(v, 'speedup_vs_float'):.2f}x")
    pair(V_RS, "BitMaj+Rescore(0.25)", "float-mean+rescore vs bitmaj+rescore")
    pair("BitMaj+Rescore(0.25)", V_BM, "bitmaj+rescore vs bitmaj (A=+rescore)")
    pair(V_RS, "Float-sub25+assign", "rescore vs float-sub25 (A=rescore)")

    # -------- [D] correctness checks --------
    say("\n[D] CORRECTNESS (original seeds): effect on NMI vs submitted")
    for va, vb in [("Rescore-fixedinit", V_RS), ("Rescore-consistent", V_RS),
                   ("Rescore-corrected", V_RS), ("Bit-maj-fixedinit", V_BM),
                   ("Float-mean-corrected", V_FM)]:
        pair(va, vb, f"{va} - {vb}")
    for v in ["Rescore-corrected", "Bit-maj-fixedinit"]:
        say(f"  {v:26} median gap vs float {med(v, 'gap_pct'):+.2f}%")
    if G is not None and len(G):
        say(f"  final exact pass differs from last shortlisted iteration: "
            f"median {100 * G.frac_final_changed.median():.3f}% of points, "
            f"max {100 * G.frac_final_changed.max():.3f}%")
        say(f"  polish to fixed point: median {G.polish_iters.median():.0f} "
            f"extra exact iters (max {G.polish_iters.max()}), converged "
            f"{int(G.polish_converged.sum())}/{len(G)}")
        say(f"  iterated rescore: median {G.rescore_iter_rounds.median():.0f} "
            f"extra rounds (max {G.rescore_iter_rounds.max()})")

    # -------- [E] float-space SSE + ARI --------
    say("\n[E] FLOAT-SPACE SSE ratio vs float (1.0 = same objective) and ARI")
    for v in [V_FF, V_BM, V_FM, V_RS, "Rescore-corrected"]:
        say(f"  {v:26} SSE ratio median {med(v, 'sse_ratio'):.4f}   "
            f"ARI median {med(v, 'ARI_mean'):.4f}")

    pd.DataFrame(pair_rows).to_csv("t1_pairs.csv", index=False)
    with open("t1_digest.txt", "w") as fh:
        fh.write("\n".join(out))
    print("\nSaved t1_summary.csv, t1_pairs.csv, t1_digest.txt")
    return S


# run_tier1(cells="all"); summarize_tier1()
