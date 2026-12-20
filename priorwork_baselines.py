"""
priorwork_baselines.py
=======================
Self-contained experiment module for the pivoted (KDD/SIGIR-style) paper.

This file now bundles EVERYTHING that used to live in the separate
`multiseed_numba_turbo.py` script — the TURBO pc64/SWAR-popcount kernels, the
k-means++ init, our variants (float Lloyd, bit-majority, float-mean LUT-ADC,
boundary rescoring), the dataset/embedding loaders, config (SEEDS, RHOS,
MAX_ITER, N_INIT, cell grids) — PLUS the prior-work baselines. There is no
longer any exec-chaining step: import or exec this one file and everything is
defined.

Two harnesses are provided:

    run_all(cells="all")                       # our methods only (Contrib. 1)
                                               #   -> multiseed_turbo_*.csv/.tex
    run_all_v2(cells="all")                    # SUPERSET: our methods + all
                                               #   prior-work baselines (C1+C2)
    run_all_v2(cells="all", shortlist_T=16)    # + popcount shortlist float-mean
                                               #   iterations (Contrib. 3)

`run_all_v2` recomputes the SAME core variants as `run_all` (Float, bit-maj,
float-mean, rescore) and simply adds FAISS / PQk-means / Bk-means / BRB on
top, so it is a strict superset. Running this file directly executes the
consolidated superset over the full 20-cell grid with the popcount shortlist:

    python priorwork_baselines.py            # == run_all_v2(cells="all",
                                             #               shortlist_T=16)

Requires D % 64 == 0 (true for 384 / 768 / 1024).

BASELINES ADDED (per cell x per seed), all at the SAME D bits/vector budget:
  FAISS-float        faiss.Kmeans (niter=50, nredo=5, seeded, all points).
  FAISS-binary       Bit-majority Lloyd identical to ours, assignment via
                     faiss.IndexBinaryFlat.search (isolates library popcount
                     vs our pc64 kernel under identical algorithm/updates).
  BRB-KMeans (adap.) Lee & Choi (SIGIR'24) adapted to dense binarized
                     embeddings: real-centroid K-Means -> binarize centroids
                     back -> reassign in binary space.
  PQk-means          Matsui et al. (ACMMM'17). Storage-matched: D/8 subquant.
                     x 8 bits = D bits/vector, Ks=256.
  Bk-means (ITQ)     Gong et al. (CVPR'15) on ITQ codes: ITQEncoder(num_bit=D)
                     + BKMeans.

Outputs: baselines_per_seed.csv, baselines_summary.csv, baselines_table.tex
(run_all also emits multiseed_turbo_per_seed.csv / _summary.csv / _appendix.tex)
"""
import os
import sys
import time
import pickle
import gc
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from numba import njit, prange

try:
    import faiss
    FAISS_OK = True
except ImportError:
    FAISS_OK = False
    print("!! faiss not installed — FAISS baselines skipped "
          "(pip install faiss-cpu)")

try:
    import pqkmeans
    PQKMEANS_OK = True
except ImportError:
    PQKMEANS_OK = False
    print("!! pqkmeans not installed — PQk-means / Bk-means skipped "
          "(pip install pqkmeans)")

# ============================================================================
# Config (identical protocol to the paper: kmeans++, n_init=5, max_iter=50)
# ============================================================================
MAX_ITER = 50
N_INIT = 5
# Final pass of float-mean K-Means:
#   "converge" (default): repeat the exact pass until no point changes, so the
#       returned assignment, its centroids and the margins are mutually consistent.
#   "single": one exact pass, as used for the paper (reproduces its tables).
FINAL_PASS = "converge"
RHOS = [0.1, 0.25, 0.50, 0.75]
SEEDS = sorted(np.random.default_rng(42).integers(0, 2**31, size=8).tolist())

DATASET_CACHE = Path("./dataset_cache")
EMB_CACHE = Path("./emb_cache")

CELLS_5 = [
    ("MiniLM-L6-v2",   "StackExchangeClustering"),
    ("EmbeddingGemma", "RedditClusteringP2P"),
    ("Qwen3-0.6B",     "20Newsgroups"),
    ("BGE-M3",         "ArxivClusteringS2S"),
    ("mxbai-large-v1", "StackExchangeClustering"),
]
ALL_MODELS = ["MiniLM-L6-v2", "EmbeddingGemma", "Qwen3-0.6B",
              "BGE-M3", "mxbai-large-v1"]
ALL_DATASETS = ["20Newsgroups", "ArxivClusteringS2S",
                "StackExchangeClustering", "RedditClusteringP2P"]
DATASET_SHORT = {"20Newsgroups": "20NG", "ArxivClusteringS2S": "Arxiv",
                 "StackExchangeClustering": "StackEx",
                 "RedditClusteringP2P": "Reddit"}
MODEL_SHORT = {"MiniLM-L6-v2": "MiniLM", "EmbeddingGemma": "Gemma",
               "Qwen3-0.6B": "Qwen3", "BGE-M3": "BGE-M3",
               "mxbai-large-v1": "mxbai"}

# ============================================================================
# pc64 SWAR popcount + kernels
# ============================================================================
M1 = np.uint64(0x5555555555555555)
M2 = np.uint64(0x3333333333333333)
M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
H01 = np.uint64(0x0101010101010101)


@njit(inline='always')
def pc64(x):
    x = x - ((x >> np.uint64(1)) & M1)
    x = (x & M2) + ((x >> np.uint64(2)) & M2)
    x = (x + (x >> np.uint64(4))) & M4
    return (x * H01) >> np.uint64(56)


@njit(parallel=True)
def hamming_row64(pw, center):
    N, W = pw.shape
    out = np.empty(N, np.int64)
    for i in prange(N):
        d = np.uint64(0)
        for w in range(W):
            d += pc64(pw[i, w] ^ center[w])
        out[i] = np.int64(d)
    return out


@njit(parallel=True)
def assign_pc64(pw, cw):
    N, W = pw.shape
    k = cw.shape[0]
    a = np.empty(N, np.int64)
    bd = np.empty(N, np.int64)
    for i in prange(N):
        bj = 0
        b = np.int64(1 << 30)
        for j in range(k):
            d = np.uint64(0)
            for w in range(W):
                d += pc64(pw[i, w] ^ cw[j, w])
            di = np.int64(d)
            if di < b:
                b = di
                bj = j
        a[i] = bj
        bd[i] = b
    return a, bd


@njit()
def build_sums(bits, a, k):
    N, D = bits.shape
    S = np.zeros((k, D), np.int64)
    cnt = np.zeros(k, np.int64)
    for i in range(N):
        c = a[i]
        cnt[c] += 1
        for d in range(D):
            S[c, d] += bits[i, d]
    return S, cnt


@njit()
def delta_update(bits, a_old, a_new, S, cnt):
    N, D = bits.shape
    nch = 0
    for i in range(N):
        o = a_old[i]
        n = a_new[i]
        if o != n:
            nch += 1
            cnt[o] -= 1
            cnt[n] += 1
            for d in range(D):
                S[o, d] -= bits[i, d]
                S[n, d] += bits[i, d]
    return nch


@njit()
def majority_pack(S, cnt, bits, rnd_idx):
    k, D = S.shape
    B = D // 8
    cb = np.zeros((k, B), np.uint8)
    for c in range(k):
        for b in range(B):
            v = 0
            for t in range(8):
                d = 8 * b + t
                if cnt[c] == 0:
                    bit = bits[rnd_idx[c], d]
                else:
                    bit = 1 if 2 * S[c, d] >= cnt[c] else 0
                if bit:
                    v |= (1 << (7 - t))
            cb[c, b] = v
    return cb


@njit()
def build_luts(centroids, B):
    """Per-centroid byte LUTs for exact p.c with +-1 points (packbits big-endian)."""
    k, D = centroids.shape
    luts = np.empty((k, B, 256), dtype=np.float32)
    for j in range(k):
        for b in range(B):
            base = np.float32(0.0)
            for t in range(8):
                base -= centroids[j, 8 * b + t]
            luts[j, b, 0] = base
            for v in range(1, 256):
                lsb = v & (-v)
                t = 0
                x = lsb
                while x > 1:
                    x >>= 1
                    t += 1
                dim = 8 * b + (7 - t)
                luts[j, b, v] = luts[j, b, v ^ lsb] \
                    + np.float32(2.0) * centroids[j, dim]
    return luts


@njit(parallel=True, fastmath=True)
def lut_full(packed, luts, c_sq, D):
    """Exact LUT-ADC assignment vs float centroids -> (assign, dist, margin)."""
    N, B = packed.shape
    k = luts.shape[0]
    a = np.empty(N, np.int64)
    dist = np.empty(N, np.float32)
    marg = np.empty(N, np.float32)
    for i in prange(N):
        s1 = np.float32(-1e30)
        s2 = np.float32(-1e30)
        bj = 0
        for j in range(k):
            ip = np.float32(0.0)
            for b in range(B):
                ip += luts[j, b, packed[i, b]]
            sc = ip - np.float32(0.5) * c_sq[j]
            if sc > s1:
                s2 = s1
                s1 = sc
                bj = j
            elif sc > s2:
                s2 = sc
        a[i] = bj
        dist[i] = D - np.float32(2.0) * s1
        marg[i] = np.float32(2.0) * (s1 - s2)
    return a, dist, marg


@njit(parallel=True, fastmath=True)
def lut_shortlist(packed, pw, cbw, luts, c_sq, D, T):
    """pc64 top-T shortlist vs binarized centroids, exact LUT on candidates."""
    N, B = packed.shape
    k = luts.shape[0]
    W = B // 8
    a = np.empty(N, np.int64)
    dist = np.empty(N, np.float32)
    marg = np.empty(N, np.float32)
    for i in prange(N):
        cand = np.empty(T, np.int64)
        cd = np.empty(T, np.int64)
        for t in range(T):
            cd[t] = 1 << 30
            cand[t] = 0
        for j in range(k):
            d = np.uint64(0)
            for w in range(W):
                d += pc64(pw[i, w] ^ cbw[j, w])
            di = np.int64(d)
            if di < cd[T - 1]:
                pos = T - 1
                while pos > 0 and cd[pos - 1] > di:
                    cd[pos] = cd[pos - 1]
                    cand[pos] = cand[pos - 1]
                    pos -= 1
                cd[pos] = di
                cand[pos] = j
        s1 = np.float32(-1e30)
        s2 = np.float32(-1e30)
        bj = 0
        for t in range(T):
            j = cand[t]
            ip = np.float32(0.0)
            for b in range(B):
                ip += luts[j, b, packed[i, b]]
            sc = ip - np.float32(0.5) * c_sq[j]
            if sc > s1:
                s2 = s1
                s1 = sc
                bj = j
            elif sc > s2:
                s2 = sc
        a[i] = bj
        dist[i] = D - np.float32(2.0) * s1
        marg[i] = np.float32(2.0) * (s1 - s2)
    return a, dist, marg


def warmup():
    b = np.random.default_rng(0).integers(0, 2, (64, 64)).astype(np.uint8)
    p = np.ascontiguousarray(np.packbits(b, axis=1))
    pw = p.view(np.uint64)
    c = np.ascontiguousarray(p[:3])
    cw = c.view(np.uint64)
    _ = hamming_row64(pw, pw[0])
    a, _ = assign_pc64(pw, cw)
    S, cnt = build_sums(b, a % 3, 3)
    _ = delta_update(b, a % 3, (a + 1) % 3, S.copy(), cnt.copy())
    _ = majority_pack(S, cnt, b, np.zeros(3, np.int64))
    cf = np.random.default_rng(0).normal(size=(3, 64)).astype(np.float32)
    l = build_luts(cf, 8)
    csq = (cf * cf).sum(1).astype(np.float32)
    _ = lut_full(p, l, csq, np.float32(64))
    _ = lut_shortlist(p, pw, cw, l, csq, np.float32(64), 2)


# ============================================================================
# Shared binary k-means++ (pc64), same probs formula as pipeline
# ============================================================================
def binary_kmeanspp(pw, k, rng):
    # NOTE: weights are Hamming^2. For +-1 points Hamming is already proportional
    # to squared Euclidean distance, so this is a non-standard (greedier) seeding.
    # Kept as used in the paper; standard weighting (Hamming^1) changes rescoring NMI by
    # +0.0009 median, 0/20 cells significant (analyses/tier1_ablation.py).
    N = pw.shape[0]
    idx0 = int(rng.integers(0, N))
    centers = [idx0]
    min_d = hamming_row64(pw, pw[idx0]).astype(np.float64)
    for _ in range(k - 1):
        probs = (min_d ** 2) + 1e-9
        probs /= probs.sum()
        nxt = int(rng.choice(N, p=probs))
        centers.append(nxt)
        min_d = np.minimum(min_d,
                           hamming_row64(pw, pw[nxt]).astype(np.float64))
    return np.array(centers)


# ============================================================================
# Variants (turbo)
# ============================================================================
def float_kmeans(X, k, seed):
    rng = np.random.default_rng(seed)
    N, _D = X.shape
    best_in, best_a = None, None
    x_sq = (X * X).sum(axis=1)
    for _ in range(N_INIT):
        idx0 = rng.integers(0, N)
        centers = [X[idx0]]
        min_d2 = ((X - X[idx0]) ** 2).sum(axis=1)
        for _ in range(k - 1):
            probs = min_d2 + 1e-12
            probs /= probs.sum()
            nxt = rng.choice(N, p=probs)
            centers.append(X[nxt])
            min_d2 = np.minimum(min_d2, ((X - X[nxt]) ** 2).sum(axis=1))
        C = np.stack(centers).astype(np.float32)
        prev = None
        for _ in range(MAX_ITER):
            c_sq = (C * C).sum(axis=1)
            a = (x_sq[:, None] + c_sq[None, :] - 2.0 * X @ C.T).argmin(axis=1)
            if prev is not None and np.array_equal(a, prev):
                break
            prev = a
            for c in range(k):
                m = X[a == c]
                C[c] = m.mean(axis=0) if len(m) else X[rng.integers(0, N)]
        c_sq = (C * C).sum(axis=1)
        d2 = x_sq[:, None] + c_sq[None, :] - 2.0 * X @ C.T
        a = d2.argmin(axis=1)
        inertia = float(d2[np.arange(N), a].sum())
        if best_in is None or inertia < best_in:
            best_in, best_a = inertia, a
    return best_a


def bitmaj_turbo(packed, pw, bits, k, seed):
    """Bit-majority: pc64 assignment + jitted incremental updates. EXACT."""
    rng = np.random.default_rng(seed)
    N = bits.shape[0]
    best_in, best_a = None, None
    for _ in range(N_INIT):
        centers = binary_kmeanspp(pw, k, rng)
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


def floatmean_turbo(packed, pw, bits, k, D, seed, shortlist_T=None,
                    final_pass=None):
    """Float-mean: LUT-ADC assignment + jitted incremental updates.
    If shortlist_T is set, iterations use the pc64 top-T filter (approx);
    the FINAL pass (margins, inertia, returned assignment) is always exact.
    final_pass: "converge" (default via FINAL_PASS) repeats the exact pass,
    updating centroids, until no point changes; "single" = as used for the paper."""
    final_pass = final_pass or FINAL_PASS
    rng = np.random.default_rng(seed)
    N = bits.shape[0]
    B = D // 8
    use_sl = shortlist_T is not None and shortlist_T < k
    best_in, best_a, best_m = None, None, None
    for _ in range(N_INIT):
        centers = binary_kmeanspp(pw, k, rng)
        a, _ = assign_pc64(
            pw, np.ascontiguousarray(packed[centers]).view(np.uint64))
        S, cnt = build_sums(bits, a, k)
        for _ in range(MAX_ITER):
            C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0
                 ).astype(np.float32)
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
        # exact final pass(es): assignment, inertia, margins (for rescoring)
        n_final = 0
        while True:
            C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
            luts = build_luts(C, B)
            c_sq = (C * C).sum(axis=1).astype(np.float32)
            a_fin, dvec, m = lut_full(packed, luts, c_sq, np.float32(D))
            if final_pass == "single":
                break
            if delta_update(bits, a, a_fin, S, cnt) == 0:
                break                                  # Lloyd fixed point
            a = a_fin
            n_final += 1
            if n_final >= 10_000:                      # safety net only
                print("warning: final pass did not converge in 10000 passes")
                break
        inertia = float(dvec.sum())
        if best_in is None or inertia < best_in:
            best_in, best_a, best_m = inertia, a_fin, m
    return best_a, best_m


def boundary_rescore(emb_float, assign, margins, rho, k):
    N, D = emb_float.shape
    n_res = int(rho * N)
    if n_res == 0:
        return assign.copy()
    idx = np.argpartition(margins, n_res - 1)[:n_res]
    Cf = np.zeros((k, D), dtype=np.float32)
    for c in range(k):
        mask = assign == c
        if mask.sum() > 0:
            Cf[c] = emb_float[mask].mean(axis=0)
    out = assign.copy()
    Xa = emb_float[idx]
    x_sq = (Xa * Xa).sum(axis=1)
    c_sq = (Cf * Cf).sum(axis=1)
    out[idx] = (x_sq[:, None] + c_sq[None, :] - 2.0 * Xa @ Cf.T).argmin(axis=1)
    return out


# ============================================================================
# I/O
# ============================================================================
def load_dataset(name):
    with open(DATASET_CACHE / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def load_embeddings(model, dataset, N):
    p = EMB_CACHE / f"{model}__{dataset}_n{N}.npy"
    if p.exists():
        return np.load(p)
    for q in EMB_CACHE.glob(f"{model}__{dataset}_n*.npy"):
        return np.load(q)
    return None
# ============================================================================
# Main
# ============================================================================
def run_all(cells=None, seeds=SEEDS, shortlist_T=None):
    if cells == "all":
        cells = [(m, d) for d in ALL_DATASETS for m in ALL_MODELS]
    elif cells is None:
        cells = CELLS_5

    print("Warming up Numba kernels (JIT)...")
    warmup()
    print(f"Seeds (n={len(seeds)}): {seeds}")
    print(f"Cells ({len(cells)}), rhos {RHOS}, "
          f"shortlist_T={shortlist_T} "
          f"({'approx float-mean iters' if shortlist_T else 'exact'})\n")

    long_rows, summary_rows = [], []
    t0_all = time.perf_counter()

    for ci, (model, dataset) in enumerate(cells, 1):
        d = load_dataset(dataset)
        labels = np.asarray(d["labels"])
        K, N = d["n_classes"], len(d["docs"])
        emb = load_embeddings(model, dataset, N)
        if emb is None:
            print(f"[SKIP] {model}/{dataset}")
            continue
        emb = emb.astype(np.float32)
        D = emb.shape[1]
        print(f"\n[{ci}/{len(cells)}] {model} / {dataset}  "
              f"N={N} D={D} K={K}  (elapsed {time.perf_counter()-t0_all:.0f}s)")

        emb_c = emb - emb.mean(axis=0, keepdims=True)
        bits = (emb_c > 0).astype(np.uint8)
        packed = np.ascontiguousarray(np.packbits(bits, axis=1))
        pw = packed.view(np.uint64)

        variants = (["Float", "Bin (bit-maj)", "Bin (float-mean)"]
                    + [f"Bin (rescore r={r:.2f})" for r in RHOS])
        nmis = {v: [] for v in variants}
        aris = {v: [] for v in variants}
        times = {v: [] for v in variants}

        for seed in seeds:
            t0 = time.perf_counter()
            a = float_kmeans(emb, K, seed)
            t_f = time.perf_counter() - t0
            nmis["Float"].append(normalized_mutual_info_score(labels, a))
            aris["Float"].append(adjusted_rand_score(labels, a))
            times["Float"].append(t_f)

            t0 = time.perf_counter()
            a = bitmaj_turbo(packed, pw, bits, K, seed)
            t_bm = time.perf_counter() - t0
            nmis["Bin (bit-maj)"].append(
                normalized_mutual_info_score(labels, a))
            aris["Bin (bit-maj)"].append(adjusted_rand_score(labels, a))
            times["Bin (bit-maj)"].append(t_bm)

            t0 = time.perf_counter()
            a_fm, margins = floatmean_turbo(packed, pw, bits, K, D, seed,
                                            shortlist_T)
            t_fm = time.perf_counter() - t0
            nmis["Bin (float-mean)"].append(
                normalized_mutual_info_score(labels, a_fm))
            aris["Bin (float-mean)"].append(adjusted_rand_score(labels, a_fm))
            times["Bin (float-mean)"].append(t_fm)

            for r in RHOS:
                t0 = time.perf_counter()
                a_rs = boundary_rescore(emb, a_fm, margins, r, K)
                t_rs = time.perf_counter() - t0
                v = f"Bin (rescore r={r:.2f})"
                nmis[v].append(normalized_mutual_info_score(labels, a_rs))
                aris[v].append(adjusted_rand_score(labels, a_rs))
                times[v].append(t_fm + t_rs)

            print(f"    seed={seed}: "
                  f"F={nmis['Float'][-1]:.4f}({t_f:.1f}s) "
                  f"Bm={nmis['Bin (bit-maj)'][-1]:.4f}({t_bm:.2f}s) "
                  f"Bmu={nmis['Bin (float-mean)'][-1]:.4f}({t_fm:.2f}s) "
                  + " ".join(
                      f"r{r:.2f}={nmis[f'Bin (rescore r={r:.2f})'][-1]:.4f}"
                      for r in RHOS))

        for v in variants:
            for si, seed in enumerate(seeds):
                long_rows.append({"model": model, "dataset": dataset,
                                  "variant": v, "seed": seed,
                                  "NMI": nmis[v][si], "ARI": aris[v][si],
                                  "time_s": round(times[v][si], 3)})

        f_nmi = np.array(nmis["Float"])
        f_t = np.mean(times["Float"])
        for v in variants:
            arr = np.array(nmis[v])
            arr_ari = np.array(aris[v])
            row = {"model": model, "dataset": dataset, "variant": v,
                   "NMI_mean": round(arr.mean(), 4),
                   "NMI_std": round(arr.std(ddof=1), 4),
                   "ARI_mean": round(arr_ari.mean(), 4),
                   "ARI_std": round(arr_ari.std(ddof=1), 4),
                   "time_mean_s": round(float(np.mean(times[v])), 2),
                   "speedup_x": round(f_t / np.mean(times[v]), 2)}
            if v != "Float":
                gaps = (arr - f_nmi) / f_nmi * 100
                t_stat, p = stats.ttest_rel(arr, f_nmi)
                row.update({"gap_mean_pct": round(gaps.mean(), 2),
                            "gap_min_pct": round(gaps.min(), 2),
                            "gap_max_pct": round(gaps.max(), 2),
                            "t_stat": round(float(t_stat), 2),
                            "p_value": round(float(p), 4)})
            summary_rows.append(row)

        del emb, emb_c, bits, packed
        gc.collect()

    long_df = pd.DataFrame(long_rows)
    summ_df = pd.DataFrame(summary_rows)
    long_df.to_csv("multiseed_turbo_per_seed.csv", index=False)
    summ_df.to_csv("multiseed_turbo_summary.csv", index=False)
    print(f"\n{'='*72}\nSaved multiseed_turbo_per_seed.csv ({len(long_df)})"
          f"\nSaved multiseed_turbo_summary.csv ({len(summ_df)})"
          f"\nTotal time: {time.perf_counter()-t0_all:.0f}s\n{'='*72}\n")
    cols = ["model", "dataset", "variant", "NMI_mean", "NMI_std",
            "gap_mean_pct", "t_stat", "p_value", "time_mean_s", "speedup_x"]
    print(summ_df[[c for c in cols if c in summ_df]].to_string(index=False))

    latex = build_latex(summ_df, shortlist_T)
    with open("multiseed_turbo_appendix.tex", "w") as f:
        f.write(latex)
    print("\nSaved multiseed_turbo_appendix.tex")
    return long_df, summ_df


def build_latex(summ_df, shortlist_T=None):
    df = summ_df.copy()
    df["ds"] = df["dataset"].map(DATASET_SHORT).fillna(df["dataset"])
    df["md"] = df["model"].map(MODEL_SHORT).fillna(df["model"])
    sl = (f" Float-mean iterations use a popcount top-{shortlist_T} "
          f"candidate filter with an exact final pass." if shortlist_T
          else "")
    out = [r"\begin{table*}[h]", r"\centering", r"\small",
           r"\caption{Multi-seed validation ($n=8$ seeds) with binary-native "
           r"kernels: hardware-popcount (SWAR on 64-bit words) assignment and "
           r"$k$-means$++$ initialization, incremental centroid updates over "
           r"reassigned points only, and exact LUT-based asymmetric distance "
           r"computation for continuous-mean centroids." + sl +
           r" NMI/ARI as mean$\pm$std; Gap = signed NMI gap vs.\ float "
           r"(mean [min, max]); paired $t$-test vs.\ float, same seed per "
           r"pair; $p>0.05$ (bold) marks equivalence. Speedup = float time / "
           r"variant time.}",
           r"\label{tab:multiseed-turbo}",
           r"\begin{tabular}{lllccccrr}", r"\toprule",
           r"Cell & Variant & NMI & ARI & Gap (\%) & $t$ & $p$ & "
           r"Time (s) & Speedup \\", r"\midrule"]
    prev = None
    for _, r in df.iterrows():
        cell = f"{r['ds']}/{r['md']}"
        if prev is not None and cell != prev:
            out.append(r"\midrule")
        prev = cell
        nmi = f"${r['NMI_mean']:.3f}{{\\scriptstyle\\pm}}{r['NMI_std']:.3f}$"
        ari = f"${r['ARI_mean']:.3f}{{\\scriptstyle\\pm}}{r['ARI_std']:.3f}$"
        if pd.notna(r.get("p_value")):
            gap = (f"${r['gap_mean_pct']:+.2f}$ "
                   f"$[{r['gap_min_pct']:+.1f},{r['gap_max_pct']:+.1f}]$")
            t_s = f"${r['t_stat']:+.2f}$"
            p = r["p_value"]
            p_s = f"$\\mathbf{{{p:.3f}}}$" if p > 0.05 else f"${p:.3f}$"
        else:
            gap = t_s = p_s = "---"
        out.append(f"{cell} & {r['variant']} & {nmi} & {ari} & {gap} & "
                   f"{t_s} & {p_s} & {r['time_mean_s']:.2f} & "
                   f"${r['speedup_x']:.2f}\\times$ \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(out)
# ============================================================================
# Baseline runners
# ============================================================================
def faiss_float_kmeans(X, k, seed):
    """faiss.Kmeans, seeded, trained on ALL points (no subsampling), then
    full assignment. niter/nredo matched to our protocol (50 / 5)."""
    N, D = X.shape
    km = faiss.Kmeans(D, k, niter=MAX_ITER, nredo=N_INIT, seed=int(seed),
                      verbose=False, max_points_per_centroid=10**7)
    km.train(np.ascontiguousarray(X))
    _, a = km.index.search(np.ascontiguousarray(X), 1)
    return a.ravel()


def faiss_binary_bitmaj(packed, bits, k, D, seed):
    """Bit-majority Lloyd with FAISS IndexBinaryFlat assignment.
    Identical init (popcount k-means++) and incremental updates as our
    bitmaj_turbo — ONLY the assignment kernel differs."""
    rng = np.random.default_rng(seed)
    pw = packed.view(np.uint64)
    N = bits.shape[0]
    best_in, best_a = None, None
    for _ in range(N_INIT):
        centers = binary_kmeanspp(pw, k, rng)
        cent_packed = np.ascontiguousarray(packed[centers])
        index = faiss.IndexBinaryFlat(D)
        index.add(cent_packed)
        dists, lbl = index.search(packed, 1)
        a = lbl.ravel().astype(np.int64)
        S, cnt = build_sums(bits, a, k)
        for _ in range(MAX_ITER):
            rnd_idx = rng.integers(0, N, k)
            cb = majority_pack(S, cnt, bits, rnd_idx)
            index.reset()
            index.add(np.ascontiguousarray(cb))
            dists, lbl = index.search(packed, 1)
            a_new = lbl.ravel().astype(np.int64)
            nch = delta_update(bits, a, a_new, S, cnt)
            a = a_new
            if nch == 0:
                break
        inertia = float(dists.ravel().sum())
        if best_in is None or inertia < best_in:
            best_in, best_a = inertia, a
    return best_a


def brb_kmeans_adapted(packed, pw, bits, k, D, seed):
    """BRB-KMeans (Lee & Choi, SIGIR'24) adapted to dense binarized
    embeddings: binary -> real-centroid K-Means -> binarize centroids back
    -> final binary assignment (popcount)."""
    a_fm, _margins = floatmean_turbo(packed, pw, bits, k, D, seed)
    # reconstruct final continuous centroids from the assignment
    S, cnt = build_sums(bits, a_fm, k)
    C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
    # back-to-binary step (the defining BRB move)
    cb = np.ascontiguousarray(np.packbits((C > 0).astype(np.uint8), axis=1))
    a_fin, _ = assign_pc64(pw, cb.view(np.uint64))
    return a_fin


class _PQCellState:
    """PQ / ITQ encoders are data-dependent: fit ONCE per cell on a seeded
    subset, reuse across seeds (per-seed refit would conflate encoder and
    clustering variance)."""
    def __init__(self):
        self.pq_encoder = None
        self.X_pq = None
        self.itq_encoder = None
        self.X_itq = None

    def fit(self, X, D):
        rng = np.random.default_rng(42)
        train_idx = rng.choice(len(X), min(len(X), 10000), replace=False)
        M = max(1, D // 8)               # storage-matched: M bytes = D bits
        self.pq_encoder = pqkmeans.encoder.PQEncoder(num_subdim=M, Ks=256)
        self.pq_encoder.fit(X[train_idx])
        self.X_pq = self.pq_encoder.transform(X)
        self.itq_encoder = pqkmeans.encoder.ITQEncoder(num_bit=D)
        self.itq_encoder.fit(X[train_idx])
        self.X_itq = self.itq_encoder.transform(X)


def pqk_means(state, k):
    try:
        km = pqkmeans.clustering.PQKMeans(encoder=state.pq_encoder, k=k,
                                          iteration=20)
    except TypeError:
        km = pqkmeans.clustering.PQKMeans(encoder=state.pq_encoder, k=k)
    return np.asarray(km.fit_predict(state.X_pq))


def bk_means(state, k, D):
    # BKMeans (binary PQ, Gong CVPR'15) has two hard constraints in the C++
    # impl: (1) input_dim must be a POWER OF 2; (2) ITQ output (bool) must be
    # cast to uint8. Caller guards the power-of-2 condition.
    Xin = np.ascontiguousarray(state.X_itq.astype(np.uint8))
    try:
        km = pqkmeans.clustering.BKMeans(k=k, input_dim=D, subspace_dim=8,
                                         iteration=20)
    except TypeError:
        km = pqkmeans.clustering.BKMeans(k=k, input_dim=D, subspace_dim=8)
    return np.asarray(km.fit_predict(Xin))


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


# ============================================================================
# Extended multi-seed harness
# ============================================================================
def run_all_v2(cells=None, seeds=None, shortlist_T=None):
    if seeds is None:
        seeds = SEEDS
    if cells == "all":
        cells = [(m, d) for d in ALL_DATASETS for m in ALL_MODELS]
    elif cells is None:
        cells = CELLS_5

    print("Warming up Numba kernels...")
    warmup()
    print(f"Seeds (n={len(seeds)}): {seeds}")
    print(f"Cells: {len(cells)}  rhos: {RHOS}  "
          f"faiss={FAISS_OK}  pqkmeans={PQKMEANS_OK}\n")

    long_rows, summary_rows = [], []
    t0_all = time.perf_counter()

    for ci, (model, dataset) in enumerate(cells, 1):
        d = load_dataset(dataset)
        labels = np.asarray(d["labels"])
        K, N = d["n_classes"], len(d["docs"])
        emb = load_embeddings(model, dataset, N)
        if emb is None:
            print(f"[SKIP] {model}/{dataset}")
            continue
        emb = emb.astype(np.float32)
        D = emb.shape[1]
        print(f"\n[{ci}/{len(cells)}] {model} / {dataset}  N={N} D={D} K={K}"
              f"  (elapsed {time.perf_counter()-t0_all:.0f}s)")

        emb_c = emb - emb.mean(axis=0, keepdims=True)
        bits = (emb_c > 0).astype(np.uint8)
        packed = np.ascontiguousarray(np.packbits(bits, axis=1))
        pw = packed.view(np.uint64)

        # fit PQ / ITQ encoders once per cell
        pq_state = None
        if PQKMEANS_OK:
            print("    fitting PQ + ITQ encoders (once per cell)...")
            t0 = time.perf_counter()
            pq_state = _PQCellState()
            try:
                pq_state.fit(emb, D)
                print(f"    encoders fit in {time.perf_counter()-t0:.1f}s")
            except Exception as e:
                print(f"    !! encoder fit failed: {type(e).__name__}: {e}")
                pq_state = None

        variants = ["Float", "Bin (bit-maj)", "Bin (float-mean)"]
        variants += [f"Bin (rescore r={r:.2f})" for r in RHOS]
        if FAISS_OK:
            variants += ["FAISS-float", "FAISS-binary"]
        variants += ["BRB-KMeans (adap.)"]
        if pq_state is not None:
            variants += ["PQk-means"]
            if _is_pow2(D):
                variants += ["Bk-means (ITQ)"]

        nmis = {v: [] for v in variants}
        aris = {v: [] for v in variants}
        times = {v: [] for v in variants}

        def record(v, a, t):
            nmis[v].append(normalized_mutual_info_score(labels, a))
            aris[v].append(adjusted_rand_score(labels, a))
            times[v].append(t)

        for seed in seeds:
            t0 = time.perf_counter()
            a = float_kmeans(emb, K, seed)
            record("Float", a, time.perf_counter() - t0)

            t0 = time.perf_counter()
            a = bitmaj_turbo(packed, pw, bits, K, seed)
            record("Bin (bit-maj)", a, time.perf_counter() - t0)

            t0 = time.perf_counter()
            a_fm, margins = floatmean_turbo(packed, pw, bits, K, D, seed,
                                            shortlist_T)
            t_fm = time.perf_counter() - t0
            record("Bin (float-mean)", a_fm, t_fm)

            for r in RHOS:
                t0 = time.perf_counter()
                a_rs = boundary_rescore(emb, a_fm, margins, r, K)
                record(f"Bin (rescore r={r:.2f})", a_rs,
                       t_fm + time.perf_counter() - t0)

            if FAISS_OK:
                t0 = time.perf_counter()
                a = faiss_float_kmeans(emb, K, seed)
                record("FAISS-float", a, time.perf_counter() - t0)

                t0 = time.perf_counter()
                a = faiss_binary_bitmaj(packed, bits, K, D, seed)
                record("FAISS-binary", a, time.perf_counter() - t0)

            t0 = time.perf_counter()
            a = brb_kmeans_adapted(packed, pw, bits, K, D, seed)
            record("BRB-KMeans (adap.)", a, time.perf_counter() - t0)

            if pq_state is not None:
                try:
                    t0 = time.perf_counter()
                    a = pqk_means(pq_state, K)
                    record("PQk-means", a, time.perf_counter() - t0)
                except Exception as e:
                    print(f"    !! PQk-means failed: {e}")
                if _is_pow2(D):
                    try:
                        t0 = time.perf_counter()
                        a = bk_means(pq_state, K, D)
                        record("Bk-means (ITQ)", a, time.perf_counter() - t0)
                    except Exception as e:
                        print(f"    !! Bk-means failed: {e}")

            print(f"    seed={seed}: " + " ".join(
                f"{v.split(' ')[0]}={nmis[v][-1]:.3f}"
                for v in variants if len(nmis[v]) > 0))

        # long rows + summary
        for v in variants:
            for si in range(len(nmis[v])):
                long_rows.append({"model": model, "dataset": dataset,
                                  "variant": v, "run": si,
                                  "NMI": nmis[v][si], "ARI": aris[v][si],
                                  "time_s": round(times[v][si], 3)})
        f_nmi = np.array(nmis["Float"])
        f_t = np.mean(times["Float"])
        bits_per_vec = {"Float": 32 * D, "FAISS-float": 32 * D}
        for v in variants:
            if len(nmis[v]) == 0:
                continue
            arr = np.array(nmis[v])
            arr_ari = np.array(aris[v])
            row = {"model": model, "dataset": dataset, "variant": v,
                   "bits_per_vec": bits_per_vec.get(v, D),
                   "NMI_mean": round(arr.mean(), 4),
                   "NMI_std": round(arr.std(ddof=1), 4),
                   "ARI_mean": round(arr_ari.mean(), 4),
                   "ARI_std": round(arr_ari.std(ddof=1), 4),
                   "time_mean_s": round(float(np.mean(times[v])), 2),
                   "speedup_x": round(f_t / np.mean(times[v]), 2)}
            if v != "Float" and len(arr) == len(f_nmi):
                gaps = (arr - f_nmi) / f_nmi * 100
                t_stat, p = stats.ttest_rel(arr, f_nmi)
                row.update({"gap_mean_pct": round(gaps.mean(), 2),
                            "gap_min_pct": round(gaps.min(), 2),
                            "gap_max_pct": round(gaps.max(), 2),
                            "t_stat": round(float(t_stat), 2),
                            "p_value": round(float(p), 4)})
            summary_rows.append(row)

        del emb, emb_c, bits, packed, pq_state
        gc.collect()

    long_df = pd.DataFrame(long_rows)
    summ_df = pd.DataFrame(summary_rows)
    long_df.to_csv("baselines_per_seed.csv", index=False)
    summ_df.to_csv("baselines_summary.csv", index=False)
    print(f"\n{'='*72}\nSaved baselines_per_seed.csv ({len(long_df)})"
          f"\nSaved baselines_summary.csv ({len(summ_df)})"
          f"\nTotal: {time.perf_counter()-t0_all:.0f}s\n{'='*72}\n")
    cols = ["model", "dataset", "variant", "bits_per_vec", "NMI_mean",
            "NMI_std", "gap_mean_pct", "p_value", "time_mean_s", "speedup_x"]
    print(summ_df[[c for c in cols if c in summ_df]].to_string(index=False))

    latex = build_latex_baselines(summ_df)
    with open("baselines_table.tex", "w") as f:
        f.write(latex)
    print("\nSaved baselines_table.tex")
    return long_df, summ_df


def build_latex_baselines(summ_df):
    df = summ_df.copy()
    df["ds"] = df["dataset"].map(DATASET_SHORT).fillna(df["dataset"])
    df["md"] = df["model"].map(MODEL_SHORT).fillna(df["model"])
    out = [r"\begin{table*}[h]", r"\centering", r"\small",
           r"\caption{Comparison against prior binary/quantized clustering "
           r"methods ($n=8$ runs; seeded where the library permits, "
           r"otherwise repetition-paired). Bits/vec is the point-storage "
           r"budget; all binary methods use $D$ bits (storage-matched). "
           r"Gap and paired $t$-test are vs.\ our float Lloyd baseline; "
           r"$p>0.05$ (bold) marks equivalence. Speedup = float time / "
           r"method time on identical hardware. BRB-KMeans is our "
           r"adaptation of the binary-to-real-and-back scheme to dense "
           r"binarized embeddings (no public reference implementation).}",
           r"\label{tab:baselines}",
           r"\begin{tabular}{llrccccrr}", r"\toprule",
           r"Cell & Method & Bits/vec & NMI & Gap (\%) & $t$ & $p$ & "
           r"Time (s) & Speedup \\", r"\midrule"]
    prev = None
    for _, r in df.iterrows():
        cell = f"{r['ds']}/{r['md']}"
        if prev is not None and cell != prev:
            out.append(r"\midrule")
        prev = cell
        nmi = f"${r['NMI_mean']:.3f}{{\\scriptstyle\\pm}}{r['NMI_std']:.3f}$"
        if pd.notna(r.get("p_value")):
            gap = f"${r['gap_mean_pct']:+.2f}$"
            t_s = f"${r['t_stat']:+.2f}$"
            p = r["p_value"]
            p_s = f"$\\mathbf{{{p:.3f}}}$" if p > 0.05 else f"${p:.3f}$"
        else:
            gap = t_s = p_s = "---"
        out.append(f"{cell} & {r['variant']} & {int(r['bits_per_vec'])} & "
                   f"{nmi} & {gap} & {t_s} & {p_s} & "
                   f"{r['time_mean_s']:.2f} & ${r['speedup_x']:.2f}\\times$"
                   f" \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(out)


if (__name__ == "__main__"
        and os.path.basename(sys.argv[0]) == "priorwork_baselines.py"):
    # Runs only as `python priorwork_baselines.py`; exec() from a notebook
    # (where __name__ is also "__main__") no longer starts the full grid.
    # Consolidated superset: our methods + all prior-work baselines, full
    # 20-cell grid, with the popcount top-16 shortlist for the float-mean
    # iterations (exact final pass preserved). See module docstring.
    run_all_v2(cells="all", shortlist_T=16)
