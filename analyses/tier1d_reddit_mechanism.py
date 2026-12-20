"""
tier1d_reddit_mechanism.py
==========================
One last look at WHY rescoring leaves a residual gap on RedditClusteringP2P.
Hubness and class size are already ruled out. Three further tests:

 (1) DOCUMENT LENGTH (Reddit only, saved labels from
     t1b_reddit_labels.npz). Per point: correct = its cluster's majority class
     equals its true class. loss = float correct & rescore wrong. Does the loss
     rate rise with document length (word-count quintiles)?
 (2) NEIGHBORHOOD PRESERVATION (all 20 cells). Overlap of each point's 10
     nearest neighbors in float space vs Hamming space (and vs int8). Is
     Reddit's local geometry distorted more by binarization, and does the
     overlap track the rescoring gap across cells?
 (3) WARM-START FLOAT REFINEMENT (all 20 cells, 8 seeds). Starting from the
     rescored partition, run full float Lloyd iterations (1 step, and to
     convergence). If this closes the Reddit gap, the residual is the basin
     the binary run lands in (optimization), not lost information.

    load_harness()
    exec(open('tier1d_reddit_mechanism.py').read())
    run_reddit_mechanism()          # ~15-25 min -> t1d_digest.txt
"""
import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import normalized_mutual_info_score as _NMI

T1D_KNN = 10
T1D_SUB = 6000
T1D_RHO = 0.25
T1D_T = 16
T1D_REDDIT = "RedditClusteringP2P"


# ---------------------------------------------------------------- helpers
def _majority_correct(truth, pred):
    """Point is correct if its cluster's majority true class == its class."""
    ok = np.zeros(len(truth), dtype=bool)
    for c in np.unique(pred):
        m = pred == c
        vals, cnt = np.unique(truth[m], return_counts=True)
        ok[m] = truth[m] == vals[cnt.argmax()]
    return ok


def _knn_float(X, k):
    N = X.shape[0]
    nn = np.empty((N, k), np.int32)
    for s in range(0, N, 1024):
        sims = X[s:s + 1024] @ X.T
        for i in range(sims.shape[0]):
            sims[i, s + i] = -np.inf
        nn[s:s + 1024] = np.argpartition(-sims, k, axis=1)[:, :k]
    return nn


def _knn_hamming(bits, k):
    P = (2.0 * bits.astype(np.float32) - 1.0)        # +-1: max dot = min Hamming
    return _knn_float(P, k)


def _overlap(a, b):
    k = a.shape[1]
    return float(np.mean([len(np.intersect1d(a[i], b[i])) / k
                          for i in range(a.shape[0])]))


def _int8(X):
    sc = np.abs(X).max(axis=0) / 127.0
    sc[sc == 0] = 1.0
    return (np.clip(np.round(X / sc), -127, 127) * sc).astype(np.float32)


def _lloyd_from(emb, a, k, max_iter=50):
    """Full float Lloyd warm-started from partition a. Returns (a1, a_conv,
    n_iter): after one step and at convergence."""
    a = a.copy()
    a1, n = None, 0
    for it in range(max_iter):
        C = np.zeros((k, emb.shape[1]), np.float32)
        for c in range(k):
            m = a == c
            if m.any():
                C[c] = emb[m].mean(axis=0)
        new = ((C * C).sum(1)[None, :] - 2.0 * emb @ C.T).argmin(axis=1)
        if a1 is None:
            a1 = new.copy()
        n = it + 1
        if np.array_equal(new, a):
            break
        a = new
    return a1, a, n


def _sse(emb, a):
    t = 0.0
    for c in np.unique(a):
        X = emb[a == c]
        t += float(((X - X.mean(0)) ** 2).sum())
    return t


# ------------------------------------------------------------------- main
def run_reddit_mechanism(do_len=True, do_nbr=True, do_warm=True,
                         cells="all", seeds=None):
    if cells == "all":
        cells = [(m, d) for d in ALL_DATASETS for m in ALL_MODELS]
    seeds = [int(s) for s in (seeds or SEEDS)]
    warmup()
    out = []

    def say(s=""):
        print(s)
        out.append(s)

    t0 = time.perf_counter()
    say("=" * 74)
    say("TIER-1d: REDDIT MECHANISM TESTS")
    say("=" * 74)

    # ------------------------------------------------ (1) document length
    if do_len and os.path.exists("t1b_reddit_labels.npz"):
        L = dict(np.load("t1b_reddit_labels.npz"))
        docs = load_dataset(T1D_REDDIT)["docs"]
        wl = np.array([len(str(d).split()) for d in docs])
        rows = []
        for mo in sorted({k.split("__")[0] for k in L}):
            truth = L[f"{mo}__truth"]
            if len(truth) != len(wl):
                say(f"  !! length mismatch for {mo}; skipped")
                continue
            for j in range(L[f"{mo}__float"].shape[0]):
                fc = _majority_correct(truth, L[f"{mo}__float"][j])
                rc = _majority_correct(truth, L[f"{mo}__rescore"][j])
                rows.append(pd.DataFrame(dict(model=mo, seed=j, words=wl,
                                              loss=(fc & ~rc).astype(float),
                                              gain=(~fc & rc).astype(float))))
        R = pd.concat(rows)
        R["net"] = R.loss - R.gain
        q = pd.qcut(R.words.rank(method="first"), 5,
                    labels=["Q1 short", "Q2", "Q3", "Q4", "Q5 long"])
        say("\n[1] DOCUMENT LENGTH (Reddit; words per doc: "
            f"median {int(np.median(wl))}, 90th pct {int(np.percentile(wl, 90))}, "
            f"> 200 words: {100 * np.mean(wl > 200):.1f}%)")
        tab = R.groupby(q, observed=True)[["loss", "gain", "net"]].mean() * 100
        for lab, r in tab.iterrows():
            say(f"  {lab:9} loss {r.loss:5.2f}%  gain {r.gain:5.2f}%  "
                f"net loss {r.net:+5.2f}%")
        pt = R.groupby("words").net.mean()
        rho, p = stats.spearmanr(pt.index, pt.values)
        say(f"  Spearman(doc length, net loss), per length value: "
            f"rho={rho:+.3f} p={p:.3g}")
        R.to_csv("t1d_length.csv", index=False)

    # ------------------------------------- (2) neighborhood preservation
    gaps = {}
    if os.path.exists("t1_per_seed.csv"):
        P = pd.read_csv("t1_per_seed.csv")
        P = P[P.seed.isin(seeds)]
        F = P[P.variant == "Float"].set_index(["model", "dataset", "seed"]).NMI
        Rr = P[P.variant == "Rescore-margin(0.25)"].set_index(
            ["model", "dataset", "seed"]).NMI
        g = (100 * (Rr - F) / F).groupby(level=[0, 1]).mean()
        gaps = g.to_dict()
    if do_nbr:
        rng = np.random.default_rng(42)
        nrows = []
        for (mo, ds) in cells:
            d = load_dataset(ds)
            N = len(d["docs"])
            emb = load_embeddings(mo, ds, N)
            if emb is None:
                continue
            emb = emb.astype(np.float32)
            idx = rng.choice(N, min(N, T1D_SUB), replace=False)
            X = emb[idx]
            Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
            bits = ((X - emb.mean(axis=0)) > 0).astype(np.uint8)
            Q = _int8(X)
            Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
            nf = _knn_float(Xn, T1D_KNN)
            ov_b = _overlap(nf, _knn_hamming(bits, T1D_KNN))
            ov_q = _overlap(nf, _knn_float(Qn, T1D_KNN))
            nrows.append(dict(model=mo, dataset=ds, knn_overlap_binary=ov_b,
                              knn_overlap_int8=ov_q,
                              rescore_gap_pct=gaps.get((mo, ds), np.nan)))
            print(f"  [2] {mo:15} {ds:24} overlap binary {ov_b:.3f} "
                  f"int8 {ov_q:.3f} ({time.perf_counter() - t0:.0f}s)")
        Nb = pd.DataFrame(nrows)
        Nb.to_csv("t1d_neighbors.csv", index=False)
        say(f"\n[2] NEIGHBORHOOD PRESERVATION (kNN@{T1D_KNN} overlap with "
            f"float, subsample {T1D_SUB})")
        for ds, gdf in Nb.groupby("dataset"):
            say(f"  {ds:26} binary {gdf.knn_overlap_binary.mean():.3f}   "
                f"int8 {gdf.knn_overlap_int8.mean():.3f}   "
                f"rescore gap {gdf.rescore_gap_pct.mean():+.2f}%")
        ok = Nb.dropna(subset=["rescore_gap_pct"])
        if len(ok) >= 5:
            r1, p1 = stats.spearmanr(ok.knn_overlap_binary, ok.rescore_gap_pct)
            say(f"  Spearman(binary overlap, rescore gap) over {len(ok)} cells: "
                f"rho={r1:+.3f} p={p1:.3g}  (positive = less distortion, "
                f"smaller gap)")

    # ---------------------------------------- (3) warm-start float refinement
    if do_warm:
        wrows = []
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
            for s in seeds:
                a_fm, m_fm = floatmean_turbo(packed, pw, bits, K, D, s, T1D_T)
                a_rs = boundary_rescore(emb, a_fm, m_fm, T1D_RHO, K)
                a1, ac, n_it = _lloyd_from(emb, a_rs, K)
                a_f = float_kmeans(emb, K, s)
                wrows.append(dict(
                    model=mo, dataset=ds, seed=s, iters_to_conv=n_it,
                    nmi_float=_NMI(labels, a_f), nmi_rescore=_NMI(labels, a_rs),
                    nmi_warm1=_NMI(labels, a1), nmi_warmconv=_NMI(labels, ac),
                    sse_float=_sse(emb, a_f), sse_rescore=_sse(emb, a_rs),
                    sse_warmconv=_sse(emb, ac),
                    agree_rescore_float=_NMI(a_rs, a_f),
                    agree_warm_float=_NMI(ac, a_f)))
            print(f"  [3] {mo:15} {ds:24} done ({time.perf_counter() - t0:.0f}s)")
        W = pd.DataFrame(wrows)
        W.to_csv("t1d_warmstart.csv", index=False)
        say("\n[3] WARM-START FLOAT REFINEMENT from the rescored partition "
            "(median over models of per-cell mean gap vs float)")
        for ds, gdf in W.groupby("dataset"):
            c = gdf.groupby("model").mean(numeric_only=True)
            gap = lambda col: 100 * ((c[col] - c.nmi_float) / c.nmi_float).median()
            say(f"  {ds:26} rescore {gap('nmi_rescore'):+.2f}%  "
                f"+1 float step {gap('nmi_warm1'):+.2f}%  "
                f"+float to conv. {gap('nmi_warmconv'):+.2f}%  | "
                f"SSE warm/float {(c.sse_warmconv / c.sse_float).median():.4f}  "
                f"iters {c.iters_to_conv.median():.0f}")
        say("  partition agreement with float (NMI between partitions, "
            "label-free):")
        for ds, gdf in W.groupby("dataset"):
            say(f"  {ds:26} rescore-vs-float {gdf.agree_rescore_float.median():.3f}"
                f"   warm-vs-float {gdf.agree_warm_float.median():.3f}")

    with open("t1d_digest.txt", "w") as fh:
        fh.write("\n".join(out))
    print(f"\nSaved t1d_digest.txt ({time.perf_counter() - t0:.0f}s)")
