"""
hubness_diagnostic.py
=====================
Tests the hubness hypothesis for why boundary rescoring leaves a residual
gap on RedditClusteringP2P (Section "The Reddit caveat"). Load AFTER
priorwork_baselines.py (reuses load_dataset, load_embeddings, ALL_MODELS,
ALL_DATASETS, the mean-centering + packbits convention).

    exec(open('priorwork_baselines.py').read())
    exec(open('hubness_diagnostic.py').read())
    df = run_hubness()                       # all 20 cells
    df = run_hubness(cells="reddit_vs_rest") # quick: Reddit + one other genre

WHAT IT MEASURES
----------------
Hubness = the high-dimensional pathology where a few points ("hubs") occur
in disproportionately many k-NN lists, distorting distance-based clustering
(Radovanovic et al., JMLR 2010). The standard scalar is the SKEWNESS of the
k-occurrence distribution N_k(x) = #{points whose k-NN list contains x};
larger positive skew = stronger hubness.

We compute S_{N_k} per (model, dataset) in TWO spaces:
  - float   : cosine/Euclidean k-NN on the L2-normalized float embeddings
              (the space float K-Means operates in)
  - hamming : k-NN under Hamming distance on the sign-thresholded bits
              (the space bit-majority / rescoring operates in)
The sharper question is whether BINARIZATION AMPLIFIES hubness
(S_hamming - S_float): if binary hubness is worse exactly where rescoring
fails, that is a mechanism, not a coincidence.

PAYLOAD
-------
Correlate S_{N_k} (and the float->hamming increase) against the per-cell
rescoring gap the main experiments already produced (gap_mean_pct at
rho=0.25, from baselines_summary.csv). A negative correlation (more hubness
-> larger NMI shortfall) supports the hypothesis.

Output: hubness_results.csv, and a scatter (hubness vs rescoring gap) if
matplotlib is available: hubness_vs_gap.pdf
"""
import gc
import numpy as np
import pandas as pd
from scipy import stats

K_NN = 10                 # neighborhood size for k-occurrence (standard: 5-10)
SUBSAMPLE = 6000          # cap points for the O(N^2) neighbor pass (memory/time)
HUBNESS_SEED = 42


def _knn_indices_float(X, k):
    """Indices of the k nearest neighbors (excluding self) per row, cosine
    space (X is L2-normalized, so cosine == dot). Chunked to bound memory."""
    N = X.shape[0]
    nn = np.empty((N, k), dtype=np.int32)
    chunk = 1024
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        sims = X[s:e] @ X.T                    # higher = closer
        for i in range(e - s):
            sims[i, s + i] = -np.inf           # exclude self
        nn[s:e] = np.argpartition(-sims, k, axis=1)[:, :k]
    return nn


def _knn_indices_hamming(bits, k):
    """k nearest neighbors under Hamming distance on packed bits.
    bits is the {0,1} array; we compare via XOR popcount, chunked."""
    N, D = bits.shape
    b = np.packbits(bits, axis=1)
    # precompute byte popcount table
    pc = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    nn = np.empty((N, k), dtype=np.int32)
    chunk = 512
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        # Hamming distance block [e-s, N] via XOR then table lookup
        x = b[s:e][:, None, :] ^ b[None, :, :]          # (e-s, N, D/8)
        dist = pc[x].sum(axis=2).astype(np.int32)       # (e-s, N)
        for i in range(e - s):
            dist[i, s + i] = np.iinfo(np.int32).max     # exclude self
        nn[s:e] = np.argpartition(dist, k, axis=1)[:, :k]
    return nn


def _kocc_skewness(nn_idx, N):
    """Skewness of the k-occurrence distribution N_k(x)."""
    counts = np.bincount(nn_idx.ravel(), minlength=N).astype(np.float64)
    return float(stats.skew(counts)), counts


def run_hubness(cells=None, seeds=None, k=K_NN, subsample=SUBSAMPLE):
    if cells == "all" or cells is None:
        cells = [(m, d) for d in ALL_DATASETS for m in ALL_MODELS]
    elif cells == "reddit_vs_rest":
        cells = [(m, d) for d in ["RedditClusteringP2P", "20Newsgroups"]
                 for m in ALL_MODELS]

    rng = np.random.default_rng(HUBNESS_SEED)
    print(f"Hubness diagnostic: k={k}  subsample={subsample}  "
          f"cells={len(cells)}\n")

    rows = []
    for ci, (model, dataset) in enumerate(cells, 1):
        d = load_dataset(dataset)
        N_full = len(d["docs"])
        emb = load_embeddings(model, dataset, N_full)
        if emb is None:
            print(f"[SKIP] {model}/{dataset}"); continue
        emb = emb.astype(np.float32)

        # subsample for the O(N^2) neighbor computation
        if N_full > subsample:
            idx = rng.choice(N_full, subsample, replace=False)
            emb = emb[idx]
        N, D = emb.shape

        # float space (as clustered): L2-normalize
        Xf = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        # hamming space (as binarized): mean-center then sign-threshold
        bits = ((emb - emb.mean(axis=0, keepdims=True)) > 0).astype(np.uint8)

        nn_f = _knn_indices_float(Xf, k)
        s_float, _ = _kocc_skewness(nn_f, N)
        nn_h = _knn_indices_hamming(bits, k)
        s_ham, _ = _kocc_skewness(nn_h, N)

        rows.append(dict(model=model, dataset=dataset, N=N, D=D,
                         skew_float=round(s_float, 3),
                         skew_hamming=round(s_ham, 3),
                         skew_increase=round(s_ham - s_float, 3)))
        print(f"[{ci}/{len(cells)}] {model:15}/{dataset:24} "
              f"S_float={s_float:6.3f}  S_ham={s_ham:6.3f}  "
              f"Δ={s_ham - s_float:+.3f}")
        del emb, Xf, bits, nn_f, nn_h
        gc.collect()

    df = pd.DataFrame(rows)

    # --- merge with rescoring gap from the main run, if available ----------
    try:
        summ = pd.read_csv("baselines_summary.csv")
        rs = summ[summ["variant"].astype(str).str.contains("rescore r=0.25")]
        rs = rs[["model", "dataset", "gap_mean_pct"]].rename(
            columns={"gap_mean_pct": "rescore_gap_pct"})
        df = df.merge(rs, on=["model", "dataset"], how="left")
    except Exception as e:
        print(f"\n(could not merge baselines_summary.csv: {e}; "
              f"add rescore_gap_pct manually to correlate)")

    df.to_csv("hubness_results.csv", index=False)

    # --- correlation payload ----------------------------------------------
    print(f"\n{'='*66}\n=== HUBNESS SUMMARY ===")
    by_ds = df.groupby("dataset")[["skew_float", "skew_hamming",
                                   "skew_increase"]].mean().round(3)
    print("Per-dataset mean skewness (higher = more hubness):")
    print(by_ds.to_string())

    if "rescore_gap_pct" in df and df["rescore_gap_pct"].notna().any():
        sub = df.dropna(subset=["rescore_gap_pct"])
        for col in ["skew_float", "skew_hamming", "skew_increase"]:
            r, p = stats.pearsonr(sub[col], sub["rescore_gap_pct"])
            rs_, ps_ = stats.spearmanr(sub[col], sub["rescore_gap_pct"])
            print(f"\ncorr({col}, rescore_gap): "
                  f"Pearson r={r:+.3f} (p={p:.3f}), "
                  f"Spearman={rs_:+.3f} (p={ps_:.3f})")
        print("\n(Negative r = more hubness accompanies a larger NMI "
              "shortfall, supporting the hypothesis.)")
        _try_plot(sub)

    print(f"{'='*66}")
    print(df.to_string(index=False))
    return df


def _try_plot(df):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not available; skipping scatter)")
        return
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    reddit = df["dataset"].str.contains("Reddit")
    ax.scatter(df.loc[~reddit, "skew_hamming"],
               df.loc[~reddit, "rescore_gap_pct"],
               c="gray", s=30, label="other datasets")
    ax.scatter(df.loc[reddit, "skew_hamming"],
               df.loc[reddit, "rescore_gap_pct"],
               c="black", marker="s", s=40, label="Reddit")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("Hamming-space k-occurrence skewness $S_{N_k}$")
    ax.set_ylabel("Rescoring NMI gap vs.\\ float (%)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("hubness_vs_gap.pdf")
    print("Saved hubness_vs_gap.pdf")


# df = run_hubness()
