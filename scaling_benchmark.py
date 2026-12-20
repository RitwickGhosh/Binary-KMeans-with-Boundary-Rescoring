"""
scaling_benchmark.py
====================
Synthetic scaling study: K-Means wall-clock vs vector count (N), cluster
count (k), and dimension (D), for all methods. Speed-only (synthetic data
has no meaningful labels); the point is asymptotic per-iteration scaling.

Load AFTER priorwork_baselines.py (provides the pc64 kernels, our methods,
and the optional FAISS/PQ baselines — everything this script reuses).

    exec(open('priorwork_baselines.py').read())
    exec(open('scaling_benchmark.py').read())
    run_scaling()                       # default grid, D=1024
    run_scaling(Ds=[384, 768, 1024])    # add dimensions later

METHODOLOGY (important for the paper):
  - FIXED iteration budget (FIXED_ITERS, default 10), single init (n_init=1).
    Every method does identical work per run, so we measure per-iteration
    KERNEL scaling, not convergence-count differences. Reported explicitly.
  - Wall-clock is min over N_TRIALS repeats (default 2 at large N, 3 small).
  - Float methods are skipped above MAX_FLOAT_N (memory ceiling) — that
    binary continues where float cannot is itself a result.
  - PQ/ITQ encoder-fit time is measured separately and NOT counted in the
    clustering wall-clock (clustering-only, as those libraries intend).

Synthetic data: mild Gaussian-blob structure (so Lloyd does realistic work),
L2-normalized, mean-centered before binarization (matches the real pipeline).

Output: scaling_results.csv (one row per method x N x k x D x trial-min)
"""
import time
import gc
import numpy as np
import pandas as pd

# ============================================================================
# Config
# ============================================================================
FIXED_ITERS = 10          # fixed Lloyd iterations (isolates per-iter scaling)
N_INIT_SCALE = 1          # single init for clean scaling
N_GRID = [10_000, 50_000, 100_000, 250_000, 1_000_000]
K_GRID = [20, 100, 250, 500]
D_DEFAULT = [768, 1024]
MAX_FLOAT_N = 1_000_000     # skip float32 methods above this (memory)
SCALE_SEED = 42

# Which methods to include (toggle as needed)
RUN_FLOAT_LLOYD = True
RUN_FAISS_FLOAT = True
RUN_BIN_BITMAJ = True
RUN_BIN_FLOATMEAN = False     # drop exact-LUT (inferior version of YOUR method)
RUN_BIN_FLOATMEAN_SL = True   # your recovery pipeline
SHORTLIST_T = 16
RUN_FAISS_BINARY = True
RUN_BRB = True                # now available
RUN_PQKMEANS = True           # clustering-only time; enc_fit_s separate
RUN_BKMEANS = True            # power-of-2 D only, auto-skips 384/768

_HAS_FAISS = False
try:
    import faiss
    _HAS_FAISS = True
except ImportError:
    _HAS_FAISS = False
try:
    import pqkmeans
    _HAS_PQ = True
except ImportError:
    _HAS_PQ = False


# ============================================================================
# Synthetic data
# ============================================================================
def make_synthetic(N, D, k, seed):
    """Mild blob structure so Lloyd converges realistically; L2-normalized."""
    rng = np.random.default_rng(seed)
    n_blobs = min(k * 2, 200)
    centers = rng.normal(scale=1.0, size=(n_blobs, D)).astype(np.float32)
    assign = rng.integers(0, n_blobs, N)
    X = centers[assign] + rng.normal(scale=1.5, size=(N, D)).astype(np.float32)
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return X.astype(np.float32)


# ============================================================================
# Fixed-iteration variants (single init, FIXED_ITERS) — speed only
# ============================================================================
def float_lloyd_fixed(X, k, iters, seed):
    rng = np.random.default_rng(seed)
    N, _D = X.shape
    x_sq = (X * X).sum(axis=1)
    idx = rng.choice(N, k, replace=False)
    C = X[idx].copy()
    for _ in range(iters):
        c_sq = (C * C).sum(axis=1)
        a = (x_sq[:, None] + c_sq[None, :] - 2.0 * X @ C.T).argmin(axis=1)
        for c in range(k):
            m = X[a == c]
            if len(m):
                C[c] = m.mean(axis=0)
    return a


def bitmaj_fixed(packed, pw, bits, k, iters, seed):
    rng = np.random.default_rng(seed)
    N = bits.shape[0]
    idx = rng.choice(N, k, replace=False)
    cw = np.ascontiguousarray(packed[idx]).view(np.uint64)
    a, _ = assign_pc64(pw, cw)
    S, cnt = build_sums(bits, a, k)
    for _ in range(iters):
        rnd_idx = rng.integers(0, N, k)
        cb = majority_pack(S, cnt, bits, rnd_idx)
        cw = np.ascontiguousarray(cb).view(np.uint64)
        a_new, _ = assign_pc64(pw, cw)
        delta_update(bits, a, a_new, S, cnt)
        a = a_new
    return a


def floatmean_fixed(packed, pw, bits, k, D, iters, seed, shortlist_T=None):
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
                                        luts, c_sq, np.float32(D),
                                        shortlist_T)
        else:
            a_new, _, _ = lut_full(packed, luts, c_sq, np.float32(D))
        delta_update(bits, a, a_new, S, cnt)
        a = a_new
    return a


def faiss_float_fixed(X, k, iters, seed):
    N, D = X.shape
    km = faiss.Kmeans(D, k, niter=iters, nredo=1, seed=int(seed),
                      verbose=False, max_points_per_centroid=10**7)
    km.train(np.ascontiguousarray(X))
    _, a = km.index.search(np.ascontiguousarray(X), 1)
    return a.ravel()


def faiss_binary_fixed(packed, bits, k, D, iters, seed):
    rng = np.random.default_rng(seed)
    N = bits.shape[0]
    idx = rng.choice(N, k, replace=False)
    index = faiss.IndexBinaryFlat(D)
    index.add(np.ascontiguousarray(packed[idx]))
    _, lbl = index.search(packed, 1)
    a = lbl.ravel().astype(np.int64)
    S, cnt = build_sums(bits, a, k)
    for _ in range(iters):
        rnd_idx = rng.integers(0, N, k)
        cb = majority_pack(S, cnt, bits, rnd_idx)
        index.reset()
        index.add(np.ascontiguousarray(cb))
        _, lbl = index.search(packed, 1)
        a_new = lbl.ravel().astype(np.int64)
        delta_update(bits, a, a_new, S, cnt)
        a = a_new
    return a


def brb_fixed(packed, pw, bits, k, D, iters, seed):
    """BRB-KMeans (adapted): float-mean Lloyd, then binarize centroids back
    and do one final popcount assignment. Same per-iteration cost as
    float-mean; the extra binarize-back is O(k*D) + one pc64 pass."""
    rng = np.random.default_rng(seed)
    N = bits.shape[0]
    B = D // 8
    idx = rng.choice(N, k, replace=False)
    a, _ = assign_pc64(pw, np.ascontiguousarray(packed[idx]).view(np.uint64))
    S, cnt = build_sums(bits, a, k)
    for _ in range(iters):
        C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
        luts = build_luts(C, B)
        c_sq = (C * C).sum(axis=1).astype(np.float32)
        a_new, _, _ = lut_full(packed, luts, c_sq, np.float32(D))
        delta_update(bits, a, a_new, S, cnt)
        a = a_new
    # binarize-back step (defining BRB move) + final popcount assignment
    C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
    cb = np.ascontiguousarray(np.packbits((C > 0).astype(np.uint8), axis=1))
    a_fin, _ = assign_pc64(pw, cb.view(np.uint64))
    return a_fin


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


# ============================================================================
# Timing helper
# ============================================================================
def timed(fn, *args, trials):
    fn(*args)  # warmup (JIT + cache)
    ts = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn(*args)
        ts.append(time.perf_counter() - t0)
    return min(ts)


# ============================================================================
# Main
# ============================================================================
def run_scaling(Ns=None, Ks=None, Ds=None, iters=FIXED_ITERS,
                max_float_N=MAX_FLOAT_N):
    Ns = Ns or N_GRID
    Ks = Ks or K_GRID
    Ds = Ds or D_DEFAULT

    print("Warming up Numba kernels...")
    warmup()
    print(f"Grid: N={Ns}  k={Ks}  D={Ds}  fixed_iters={iters}  "
          f"n_init=1\nfaiss={_HAS_FAISS}  pqkmeans={_HAS_PQ}  "
          f"max_float_N={max_float_N}\n")

    rows = []
    t_start = time.perf_counter()

    for D in Ds:
        for N in Ns:
            trials = 3 if N <= 100_000 else 2
            X = make_synthetic(N, D, max(Ks), SCALE_SEED)
            Xc = X - X.mean(axis=0, keepdims=True)
            bits = (Xc > 0).astype(np.uint8)
            packed = np.ascontiguousarray(np.packbits(bits, axis=1))
            pw = packed.view(np.uint64)
            float_ok = N <= max_float_N

            # PQ/ITQ encoders fit once per (D, N) — timed separately
            pq_state = None
            enc_fit_s = None
            if _HAS_PQ and (RUN_PQKMEANS or RUN_BKMEANS):
                try:
                    t0 = time.perf_counter()
                    tr = X[np.random.default_rng(SCALE_SEED).choice(
                        N, min(N, 10000), replace=False)]
                    pqe = pqkmeans.encoder.PQEncoder(num_subdim=D // 8, Ks=256)
                    pqe.fit(tr)
                    Xpq = pqe.transform(X)
                    itqe = None
                    Xitq = None
                    if RUN_BKMEANS and _is_pow2(D):
                        itqe = pqkmeans.encoder.ITQEncoder(num_bit=D)
                        itqe.fit(tr)
                        Xitq = itqe.transform(X).astype(np.uint8)
                    enc_fit_s = time.perf_counter() - t0
                    pq_state = (pqe, Xpq, itqe, Xitq)
                except Exception as e:
                    print(f"    encoder fit failed at N={N} D={D}: {e}")

            for k in Ks:
                if k >= N:
                    continue
                print(f"[D={D} N={N:>9,} k={k:>4}] trials={trials} "
                      f"float={'yes' if float_ok else 'SKIP(mem)'} "
                      f"(elapsed {time.perf_counter()-t_start:.0f}s)")

                res = {"D": D, "N": N, "k": k, "iters": iters,
                       "packed_MB": round(packed.nbytes / 1e6, 1),
                       "float_MB": round(X.nbytes / 1e6, 1),
                       "enc_fit_s": round(enc_fit_s, 2) if enc_fit_s else None}

                if RUN_FLOAT_LLOYD and float_ok:
                    res["float_lloyd_s"] = timed(float_lloyd_fixed, X, k,
                                                 iters, SCALE_SEED,
                                                 trials=trials)
                if RUN_FAISS_FLOAT and _HAS_FAISS and float_ok:
                    res["faiss_float_s"] = timed(faiss_float_fixed, X, k,
                                                 iters, SCALE_SEED,
                                                 trials=trials)
                if RUN_BIN_BITMAJ:
                    res["bin_bitmaj_s"] = timed(bitmaj_fixed, packed, pw,
                                                bits, k, iters, SCALE_SEED,
                                                trials=trials)
                if RUN_BIN_FLOATMEAN:
                    res["bin_floatmean_s"] = timed(floatmean_fixed, packed,
                                                   pw, bits, k, D, iters,
                                                   SCALE_SEED, trials=trials)
                if RUN_BIN_FLOATMEAN_SL and SHORTLIST_T < k:
                    res["bin_floatmean_sl_s"] = timed(
                        floatmean_fixed, packed, pw, bits, k, D, iters,
                        SCALE_SEED, SHORTLIST_T, trials=trials)
                if RUN_FAISS_BINARY and _HAS_FAISS:
                    res["faiss_binary_s"] = timed(faiss_binary_fixed, packed,
                                                  bits, k, D, iters,
                                                  SCALE_SEED, trials=trials)
                if RUN_BRB:
                    res["brb_s"] = timed(brb_fixed, packed, pw, bits, k, D,
                                         iters, SCALE_SEED, trials=trials)
                if RUN_PQKMEANS and pq_state is not None:
                    pqe, Xpq, _, _ = pq_state
                    def _pqk():
                        try:
                            km = pqkmeans.clustering.PQKMeans(
                                encoder=pqe, k=k, iteration=iters)
                        except TypeError:
                            km = pqkmeans.clustering.PQKMeans(
                                encoder=pqe, k=k)
                        return km.fit_predict(Xpq)
                    try:
                        res["pqkmeans_s"] = timed(_pqk, trials=max(1, trials - 1))
                    except Exception as e:
                        print(f"    pqkmeans failed: {e}")
                if (RUN_BKMEANS and pq_state is not None and _is_pow2(D)
                        and pq_state[3] is not None):
                    _, _, _, Xitq = pq_state
                    def _bk():
                        try:
                            km = pqkmeans.clustering.BKMeans(
                                k=k, input_dim=D, subspace_dim=8,
                                iteration=iters)
                        except TypeError:
                            km = pqkmeans.clustering.BKMeans(
                                k=k, input_dim=D, subspace_dim=8)
                        return km.fit_predict(np.ascontiguousarray(Xitq))
                    try:
                        res["bkmeans_s"] = timed(_bk, trials=max(1, trials - 1))
                    except Exception as e:
                        print(f"    bkmeans failed: {e}")

                # speedups vs float lloyd (where available)
                base = res.get("float_lloyd_s")
                if base:
                    for key in ["faiss_float_s", "bin_bitmaj_s",
                                "bin_floatmean_s", "bin_floatmean_sl_s",
                                "faiss_binary_s", "brb_s", "pqkmeans_s",
                                "bkmeans_s"]:
                        if res.get(key):
                            # strip only the trailing '_s' (rsplit), so
                            # 'bin_floatmean_sl_s' -> 'bin_floatmean_sl_speedup'
                            spd_key = key[:-2] + "_speedup"
                            res[spd_key] = round(base / res[key], 2)

                # compact print
                def g(kk):
                    v = res.get(kk)
                    return f"{v:7.3f}s" if v else "   --  "
                print(f"    float={g('float_lloyd_s')} "
                      f"faiss-f={g('faiss_float_s')} "
                      f"bitmaj={g('bin_bitmaj_s')} "
                      f"floatmean={g('bin_floatmean_s')} "
                      f"fm-SL={g('bin_floatmean_sl_s')} "
                      f"faiss-b={g('faiss_binary_s')} "
                      f"brb={g('brb_s')} "
                      f"pqk={g('pqkmeans_s')} bk={g('bkmeans_s')}")
                if base:
                    print(f"    speedups vs float: "
                          f"bitmaj={res.get('bin_bitmaj_speedup','--')}x "
                          f"floatmean={res.get('bin_floatmean_speedup','--')}x "
                          f"fm-SL={res.get('bin_floatmean_sl_speedup','--')}x "
                          f"faiss-b={res.get('faiss_binary_speedup','--')}x")

                rows.append(res)

            del X, Xc, bits, packed, pq_state
            gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv("scaling_results.csv", index=False)
    print(f"\n{'='*72}\nSaved scaling_results.csv ({len(df)} rows)"
          f"\nTotal: {time.perf_counter()-t_start:.0f}s\n{'='*72}")
    return df


if __name__ == "__main__":
    run_scaling()
