"""
int8_compare.py
===============
int8 experiments for the pivoted paper. Load AFTER the consolidated
priorwork_baselines.py (which defines the kernels, loaders, float_kmeans,
floatmean_turbo, boundary_rescore, SEEDS, RHOS, MAX_ITER, N_INIT,
ALL_MODELS, ALL_DATASETS, CELLS_5, and the mean-centering convention):

    exec(open('priorwork_baselines.py').read())
    exec(open('int8_compare.py').read())

    # (A) int8 clustering reference regime (int8 vs float K-Means):
    df_ref = run_int8(cells="all")

    # (B) NEW: int8 *rescoring* vs float rescoring (rho=0.25), all 20 cells:
    df_rs  = run_int8_rescore(cells="all")

TWO EXPERIMENTS
---------------
(A) run_int8            : cluster float32 vs int8-dequant embeddings with the
                          SAME float Lloyd. Quantifies int8 as a standalone
                          clustering representation (the "reference regime").

(B) run_int8_rescore    : NEW. Runs float-mean K-Means once per (cell, seed),
                          then boundary-rescores the SAME assignment/margins
                          TWICE at each rho: once against float embeddings
                          (the paper's method) and once against int8-dequant
                          embeddings. Only the rescoring representation
                          differs, so any NMI/time delta is the float->int8
                          swap in the recovery step alone. Tests the
                          "int8 rescoring" idea: comparable accuracy, but the
                          retained representation for rescored points is 8
                          bits/dim (int8) instead of 32 (float) -- 4x cheaper.

STORAGE CONTEXT
    float32 = 32 bit/dim (1x) ; int8 = 8 bit/dim (4x) ; binary = 1 bit/dim (32x)

Outputs: int8_compare.csv, int8_rescore_per_seed.csv, int8_rescore_summary.csv
"""
import time
import gc
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (normalized_mutual_info_score,
                             adjusted_rand_score)


def int8_quantize(X):
    """Per-dimension symmetric int8 quantize -> dequantize to float32.
    scale_j = max_i |X_ij| / 127 ; q = clip(round(X/scale), -127, 127).
    Returns the dequantized float32 array an int8 store would reconstruct."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    scale = np.abs(X).max(axis=0) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.round(X / scale), -127, 127).astype(np.int8)
    return (q.astype(np.float32) * scale).astype(np.float32)


# ===========================================================================
# (A) int8 vs float CLUSTERING  (reference regime)
# ===========================================================================
def run_int8(cells=None, seeds=None):
    if seeds is None:
        seeds = SEEDS
    if cells == "all":
        cells = [(m, d) for d in ALL_DATASETS for m in ALL_MODELS]
    elif cells is None:
        cells = CELLS_5

    print(f"[A] int8 vs float CLUSTERING — seeds(n={len(seeds)})  "
          f"cells={len(cells)}\n")
    rows, t0_all = [], time.perf_counter()

    for ci, (model, dataset) in enumerate(cells, 1):
        d = load_dataset(dataset)
        labels = np.asarray(d["labels"])
        K, N = d["n_classes"], len(d["docs"])
        emb = load_embeddings(model, dataset, N)
        if emb is None:
            print(f"[SKIP] {model}/{dataset}"); continue
        emb = emb.astype(np.float32); D = emb.shape[1]
        emb_q = int8_quantize(emb)
        print(f"[{ci}/{len(cells)}] {model}/{dataset} N={N} D={D} K={K}")

        f_nmi, q_nmi, f_t, q_t = [], [], [], []
        for s in seeds:
            t0 = time.perf_counter(); a = float_kmeans(emb, K, s)
            f_t.append(time.perf_counter()-t0)
            f_nmi.append(normalized_mutual_info_score(labels, a))
            t0 = time.perf_counter(); a = float_kmeans(emb_q, K, s)
            q_t.append(time.perf_counter()-t0)
            q_nmi.append(normalized_mutual_info_score(labels, a))
        f_nmi, q_nmi = np.array(f_nmi), np.array(q_nmi)
        gaps = (q_nmi - f_nmi)/f_nmi*100.0
        t_stat, p = stats.ttest_rel(q_nmi, f_nmi)
        rows.append(dict(model=model, dataset=dataset, k=K, bits_per_vec=8*D,
            float_NMI_mean=round(f_nmi.mean(),4), int8_NMI_mean=round(q_nmi.mean(),4),
            gap_mean_pct=round(gaps.mean(),2), gap_min_pct=round(gaps.min(),2),
            gap_max_pct=round(gaps.max(),2), p_value=round(float(p),4),
            speed_ratio=round(float(np.mean(f_t)/np.mean(q_t)),2)))
        print(f"    float={f_nmi.mean():.4f} int8={q_nmi.mean():.4f} "
              f"gap={gaps.mean():+.2f}% p={p:.3f}")
        del emb, emb_q; gc.collect()

    df = pd.DataFrame(rows); df.to_csv("int8_compare.csv", index=False)
    print(f"\n=== [A] AGGREGATE ({len(df)}) ===")
    print(f"median gap {df.gap_mean_pct.median():+.2f}%  "
          f"equiv(p>0.05) {(df.p_value>0.05).sum()}/{len(df)}  "
          f"median speed {df.speed_ratio.median():.2f}x  "
          f"({time.perf_counter()-t0_all:.0f}s)")
    return df


# ===========================================================================
# (B) int8 RESCORING vs float RESCORING  (NEW)
# ===========================================================================
def run_int8_rescore(cells=None, seeds=None, rhos=None, shortlist_T=16):
    """For each (cell, seed): run float-mean K-Means ONCE, then rescore the
    same assignment/margins against float vs int8-dequant embeddings, at each
    rho. Isolates the float->int8 swap in the recovery step."""
    if seeds is None:
        seeds = SEEDS
    if rhos is None:
        rhos = RHOS
    if cells == "all":
        cells = [(m, d) for d in ALL_DATASETS for m in ALL_MODELS]
    elif cells is None:
        cells = CELLS_5

    print("Warming up Numba kernels...")
    warmup()
    print(f"[B] int8 RESCORING vs float — seeds(n={len(seeds)})  "
          f"cells={len(cells)}  rhos={rhos}  shortlist_T={shortlist_T}\n")

    long_rows, summ_rows, t0_all = [], [], time.perf_counter()

    for ci, (model, dataset) in enumerate(cells, 1):
        d = load_dataset(dataset)
        labels = np.asarray(d["labels"])
        K, N = d["n_classes"], len(d["docs"])
        emb = load_embeddings(model, dataset, N)
        if emb is None:
            print(f"[SKIP] {model}/{dataset}"); continue
        emb = emb.astype(np.float32); D = emb.shape[1]
        emb_c = emb - emb.mean(axis=0, keepdims=True)
        bits = (emb_c > 0).astype(np.uint8)
        packed = np.ascontiguousarray(np.packbits(bits, axis=1))
        pw = packed.view(np.uint64)
        emb_q = int8_quantize(emb)                       # int8 view (once)
        print(f"[{ci}/{len(cells)}] {model}/{dataset} N={N} D={D} K={K}"
              f"  (elapsed {time.perf_counter()-t0_all:.0f}s)")

        # per-rho accumulators
        acc = {r: {"f_nmi": [], "i_nmi": [], "f_t": [], "i_t": []}
               for r in rhos}
        for s in seeds:
            # float-mean assignment + margins computed ONCE per seed
            a_fm, margins = floatmean_turbo(packed, pw, bits, K, D, s,
                                            shortlist_T)
            for r in rhos:
                t0 = time.perf_counter()
                a_f = boundary_rescore(emb,   a_fm, margins, r, K)   # float
                tf = time.perf_counter() - t0
                t0 = time.perf_counter()
                a_i = boundary_rescore(emb_q, a_fm, margins, r, K)   # int8
                ti = time.perf_counter() - t0
                acc[r]["f_nmi"].append(normalized_mutual_info_score(labels, a_f))
                acc[r]["i_nmi"].append(normalized_mutual_info_score(labels, a_i))
                acc[r]["f_t"].append(tf); acc[r]["i_t"].append(ti)

        for r in rhos:
            f_nmi = np.array(acc[r]["f_nmi"]); i_nmi = np.array(acc[r]["i_nmi"])
            for si in range(len(f_nmi)):
                long_rows.append(dict(model=model, dataset=dataset, rho=r,
                    run=si, float_rs_NMI=f_nmi[si], int8_rs_NMI=i_nmi[si]))
            # int8-rescore vs float-rescore (paired over seeds)
            delta = i_nmi - f_nmi                       # absolute NMI diff
            gap = delta / f_nmi * 100.0                 # percent
            if np.allclose(delta, 0.0):
                # int8 and float rescoring identical on every seed:
                # paired t-test is undefined (zero variance) -> equivalent.
                t_stat, p = 0.0, 1.0
            else:
                t_stat, p = stats.ttest_rel(i_nmi, f_nmi)
            summ_rows.append(dict(model=model, dataset=dataset, rho=r,
                float_rs_NMI_mean=round(f_nmi.mean(),4),
                int8_rs_NMI_mean=round(i_nmi.mean(),4),
                delta_NMI_mean=round(delta.mean(),4),
                gap_mean_pct=round(gap.mean(),3),
                gap_min_pct=round(gap.min(),3), gap_max_pct=round(gap.max(),3),
                p_value=round(float(p),4),
                float_rs_time_s=round(float(np.mean(acc[r]["f_t"])),4),
                int8_rs_time_s=round(float(np.mean(acc[r]["i_t"])),4)))
            if abs(r - 0.25) < 1e-9:
                print(f"    rho=0.25  float={f_nmi.mean():.4f} "
                      f"int8={i_nmi.mean():.4f}  dNMI={delta.mean():+.4f} "
                      f"({gap.mean():+.2f}%)  p={p:.3f}")
        del emb, emb_c, bits, packed, emb_q; gc.collect()

    long_df = pd.DataFrame(long_rows); summ_df = pd.DataFrame(summ_rows)
    long_df.to_csv("int8_rescore_per_seed.csv", index=False)
    summ_df.to_csv("int8_rescore_summary.csv", index=False)

    # headline aggregate at rho=0.25
    r25 = summ_df[np.isclose(summ_df.rho, 0.25)]
    print(f"\n{'='*68}\n=== [B] int8 RESCORING vs float RESCORING  (rho=0.25) ===")
    print(f"cells: {len(r25)}")
    print(f"median |int8-float| NMI gap : {r25.gap_mean_pct.median():+.3f}%  "
          f"(mean {r25.gap_mean_pct.mean():+.3f}%)")
    print(f"gap range                   : "
          f"[{r25.gap_mean_pct.min():+.3f}%, {r25.gap_mean_pct.max():+.3f}%]")
    print(f"cells |gap| <= 0.5%         : {(r25.gap_mean_pct.abs()<=0.5).sum()}/{len(r25)}")
    print(f"cells equiv (p>0.05)        : {(r25.p_value>0.05).sum()}/{len(r25)}")
    print(f"median int8-rescore NMI     : {r25.int8_rs_NMI_mean.median():.4f}")
    print(f"median float-rescore NMI    : {r25.float_rs_NMI_mean.median():.4f}")
    print(f"storage of rescored pts     : int8 8 bit/dim vs float 32 (4x less)")
    print(f"Total: {time.perf_counter()-t0_all:.0f}s\n{'='*68}")
    print(r25[["model","dataset","float_rs_NMI_mean","int8_rs_NMI_mean",
               "gap_mean_pct","p_value"]].to_string(index=False))
    return long_df, summ_df


# df_ref = run_int8(cells="all")
# long_df, summ_df = run_int8_rescore(cells="all")


# ===========================================================================
# (C) SYNTHETIC-SCALING: int8 rescoring vs float rescoring at large N
# ===========================================================================
# Speed-focused (synthetic data has no meaningful labels), mirroring
# scaling_benchmark.py: mild Gaussian-blob data, L2-normalized, mean-centered
# before binarization; fixed iterations; min-over-trials wall-clock. Reuses
# the pc64 / LUT kernels from priorwork_baselines.py. Measures the cost of the
# rescoring STEP itself (float vs int8), plus quality agreement between the
# two on the same converged assignment/margins.
#
#   df = run_int8_rescore_scaling()                     # default 1M grid
#   df = run_int8_rescore_scaling(Ns=[1_000_000],
#                                 Ks=[100], Ds=[1024])  # customizable

def _make_synthetic_scale(N, D, k, seed):
    """Same recipe as scaling_benchmark.make_synthetic (blobs, L2-normed)."""
    rng = np.random.default_rng(seed)
    n_blobs = min(k * 2, 200)
    centers = rng.normal(scale=1.0, size=(n_blobs, D)).astype(np.float32)
    assign = rng.integers(0, n_blobs, N)
    X = centers[assign] + rng.normal(scale=1.5, size=(N, D)).astype(np.float32)
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return X.astype(np.float32)


def _floatmean_assign_margins(packed, pw, bits, k, D, iters, seed,
                              shortlist_T):
    """Fixed-iteration float-mean (single init) returning the FINAL exact
    assignment AND margins (exact full LUT pass at the end, no shortlist),
    matching the real pipeline's 'iterations approximate, final exact' rule."""
    rng = np.random.default_rng(seed)
    N = bits.shape[0]
    B = D // 8
    use_sl = shortlist_T is not None and shortlist_T < k
    idx = rng.choice(N, k, replace=False)
    a, _ = assign_pc64(pw, np.ascontiguousarray(packed[idx]).view(np.uint64))
    S, cnt = build_sums(bits, a, k)
    for _ in range(iters):
        C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
        luts = build_luts(C, B)
        c_sq = (C * C).sum(axis=1).astype(np.float32)
        if use_sl:
            cb = np.ascontiguousarray(
                np.packbits((C > 0).astype(np.uint8), axis=1))
            a_new, _, _ = lut_shortlist(packed, pw, cb.view(np.uint64),
                                        luts, c_sq, np.float32(D), shortlist_T)
        else:
            a_new, _, _ = lut_full(packed, luts, c_sq, np.float32(D))
        delta_update(bits, a, a_new, S, cnt)
        a = a_new
    # exact final pass for assignment + margins (no shortlist)
    C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
    luts = build_luts(C, B)
    c_sq = (C * C).sum(axis=1).astype(np.float32)
    a_fin, _dist, marg = lut_full(packed, luts, c_sq, np.float32(D))
    return a_fin, marg


def run_int8_rescore_scaling(Ns=None, Ks=None, Ds=None, rho=0.25,
                             iters=None, shortlist_T=16, trials=None,
                             seed=42):
    """Synthetic large-N comparison of the FULL rescoring pipeline
    (float-mean clustering + boundary rescoring), float vs int8. Speed-only
    (synthetic labels are not meaningful). For each (D, N, k) we report:
      - full_float_s : clustering + rescore-against-float, end to end
      - full_int8_s  : clustering + rescore-against-int8,  end to end
      - rescore_float_s / rescore_int8_s : the rescore STEP alone
      - pipeline_speed_ratio : full_float_s / full_int8_s (~1.0 expected)
      - nmi_int8_vs_float : agreement of the two resulting partitions
    The clustering phase is shared work; the only difference between the two
    pipelines is which representation the rescore step reads (float vs int8),
    so 'total' cost is near-identical while int8 stores 4x less."""
    Ns = Ns or [1_000_000]
    Ks = Ks or [20, 100, 250, 500]
    Ds = Ds or [1024]
    iters = 10 if iters is None else iters

    print("Warming up Numba kernels...")
    warmup()
    print(f"[C] SYNTHETIC int8 vs float FULL RESCORE PIPELINE — "
          f"N={Ns} k={Ks} D={Ds} rho={rho} iters={iters} "
          f"shortlist_T={shortlist_T}\n")

    rows, t0_all = [], time.perf_counter()
    for D in Ds:
        for N in Ns:
            tr = trials if trials is not None else (3 if N <= 100_000 else 2)
            X = _make_synthetic_scale(N, D, max(Ks), seed)
            emb_q = int8_quantize(X)
            Xc = X - X.mean(axis=0, keepdims=True)
            bits = (Xc > 0).astype(np.uint8)
            packed = np.ascontiguousarray(np.packbits(bits, axis=1))
            pw = packed.view(np.uint64)

            for k in Ks:
                if k >= N:
                    continue

                # ---- FULL pipeline timed end to end (clustering + rescore) --
                def _full(emb_rescore):
                    a_fm, marg = _floatmean_assign_margins(
                        packed, pw, bits, k, D, iters, seed, shortlist_T)
                    return boundary_rescore(emb_rescore, a_fm, marg, rho, k)

                full_f = _time_min(lambda: _full(X),     tr)
                full_i = _time_min(lambda: _full(emb_q), tr)

                # ---- rescore STEP alone (shared clustering done once) -------
                a_fm, marg = _floatmean_assign_margins(
                    packed, pw, bits, k, D, iters, seed, shortlist_T)
                rs_f = _time_min(lambda: boundary_rescore(X,     a_fm, marg,
                                                          rho, k), tr)
                rs_i = _time_min(lambda: boundary_rescore(emb_q, a_fm, marg,
                                                          rho, k), tr)
                a_f = boundary_rescore(X,     a_fm, marg, rho, k)
                a_i = boundary_rescore(emb_q, a_fm, marg, rho, k)
                agree = normalized_mutual_info_score(a_f, a_i)   # 1.0 = same
                frac_diff = float(np.mean(a_f != a_i))

                row = dict(D=D, N=N, k=k, rho=rho, iters=iters,
                           full_float_s=round(full_f, 3),
                           full_int8_s=round(full_i, 3),
                           pipeline_speed_ratio=round(full_f / full_i, 2)
                           if full_i > 0 else None,
                           rescore_float_s=round(rs_f, 4),
                           rescore_int8_s=round(rs_i, 4),
                           rescore_speed_ratio=round(rs_f / rs_i, 2)
                           if rs_i > 0 else None,
                           nmi_int8_vs_float=round(agree, 5),
                           frac_points_differ=round(frac_diff, 5))
                rows.append(row)
                print(f"[D={D} N={N:>9,} k={k:>4}]  "
                      f"full: float={full_f:7.3f}s int8={full_i:7.3f}s "
                      f"({row['pipeline_speed_ratio']}x)  |  "
                      f"rescore-step: f={rs_f:.3f}s i={rs_i:.3f}s  |  "
                      f"int8-vs-float NMI={agree:.5f} "
                      f"(differ {100*frac_diff:.3f}%)")

            del X, emb_q, Xc, bits, packed
            gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv("int8_rescore_scaling.csv", index=False)
    print(f"\n{'='*70}\nSaved int8_rescore_scaling.csv ({len(df)} rows)")
    print(f"median FULL-pipeline speed ratio (float/int8): "
          f"{df.pipeline_speed_ratio.median():.2f}x  (~1.0 expected)")
    print(f"median rescore-STEP speed ratio (float/int8) : "
          f"{df.rescore_speed_ratio.median():.2f}x")
    print(f"median int8-vs-float partition agreement NMI : "
          f"{df.nmi_int8_vs_float.median():.5f}  (1.0 = identical)")
    print(f"storage of retained rep: int8 8 bit/dim vs float 32 (4x less)")
    print(f"Total: {time.perf_counter()-t0_all:.0f}s\n{'='*70}")
    return df


def _time_min(fn, trials):
    fn()  # warmup (JIT + cache)
    ts = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


# df = run_int8_rescore_scaling()
