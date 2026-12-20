"""
tier1b_k_reddit.py
==================
Two small follow-ups (submitted code paths, original 8 seeds):

 (A) k != K  : one model, all 4 datasets, k in {K/2, K, 2K}.
               Float, Bit-maj, Float-mean, Rescore(0.25); NMI, ARI and float-space
               SSE; gap vs float at the SAME k, paired t-test, TOST (Delta=0.01).
 (B) Reddit per-class : 5 models x 8 seeds, float vs rescore labels saved;
               per true class: size and F1 of the class vs its best-matching
               cluster; does the rescore - float F1 drop track class size?

    load_harness()                                   # both files, guarded
    exec(open('tier1b_k_reddit.py').read())
    run_tier1b()                                      # resumable
    summarize_tier1b()                                # -> t1b_digest.txt

Outputs: t1b_ksweep.csv, t1b_reddit_labels.npz, t1b_reddit_class.csv,
         t1b_digest.txt
"""
import os
import math
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (normalized_mutual_info_score as _NMI,
                             adjusted_rand_score as _ARI)

T1B_MODEL = "Qwen3-0.6B"
T1B_KFACTORS = (0.5, 1.0, 2.0)
T1B_RHO = 0.25
T1B_T = 16
T1B_DELTA = 0.01
T1B_REDDIT = "RedditClusteringP2P"
T1B_KS_CSV = "t1b_ksweep.csv"
T1B_LAB = "t1b_reddit_labels.npz"


def _sse(emb, a):
    tot = 0.0
    for c in np.unique(a):
        X = emb[a == c]
        tot += float(((X - X.mean(axis=0)) ** 2).sum())
    return tot


def _prep(model, dataset):
    d = load_dataset(dataset)
    labels = np.asarray(d["labels"])
    K, N = d["n_classes"], len(d["docs"])
    emb = load_embeddings(model, dataset, N)
    if emb is None:
        return None
    emb = emb.astype(np.float32)
    bits = ((emb - emb.mean(axis=0, keepdims=True)) > 0).astype(np.uint8)
    packed = np.ascontiguousarray(np.packbits(bits, axis=1))
    return dict(labels=labels, K=K, N=N, emb=emb, bits=bits, packed=packed,
                pw=packed.view(np.uint64), D=emb.shape[1])


def _methods(P, k, s):
    """Run the four submitted methods at cluster count k, seed s."""
    out = {}
    t0 = time.perf_counter()
    out["Float"] = (float_kmeans(P["emb"], k, s), time.perf_counter() - t0)
    t0 = time.perf_counter()
    out["Bit-maj"] = (bitmaj_turbo(P["packed"], P["pw"], P["bits"], k, s),
                      time.perf_counter() - t0)
    t0 = time.perf_counter()
    a_fm, m_fm = floatmean_turbo(P["packed"], P["pw"], P["bits"], k, P["D"], s,
                                 T1B_T)
    t_fm = time.perf_counter() - t0
    out["Float-mean"] = (a_fm, t_fm)
    t0 = time.perf_counter()
    a_rs = boundary_rescore(P["emb"], a_fm, m_fm, T1B_RHO, k)
    out["Rescore(0.25)"] = (a_rs, t_fm + time.perf_counter() - t0)
    return out


# ---------------------------------------------------------------------------
def run_tier1b(model=T1B_MODEL, datasets=None, kfactors=T1B_KFACTORS,
               reddit_models=None, seeds=None, do_ksweep=True, do_reddit=True):
    seeds = [int(s) for s in (seeds or SEEDS)]
    datasets = datasets or list(ALL_DATASETS)
    reddit_models = reddit_models or list(ALL_MODELS)
    print("Warming up Numba kernels...")
    warmup()
    t_all = time.perf_counter()

    # ------------------------------ (A) k sweep ----------------------------
    if do_ksweep:
        done = set()
        if os.path.exists(T1B_KS_CSV):
            d0 = pd.read_csv(T1B_KS_CSV)
            done = set(zip(d0.dataset, d0.kfactor))
        for ds in datasets:
            P = _prep(model, ds)
            if P is None:
                print(f"[SKIP] {model}/{ds}")
                continue
            for f in kfactors:
                if (ds, f) in done:
                    print(f"[A] {ds} k={f}K already done, skip")
                    continue
                k = max(2, int(round(f * P["K"])))
                rows = []
                for s in seeds:
                    for v, (a, t) in _methods(P, k, s).items():
                        rows.append(dict(model=model, dataset=ds, K=P["K"],
                                         kfactor=f, k=k, variant=v, seed=s,
                                         NMI=_NMI(P["labels"], a),
                                         ARI=_ARI(P["labels"], a),
                                         SSE=_sse(P["emb"], a), time_s=t))
                pd.DataFrame(rows).to_csv(T1B_KS_CSV, mode="a", index=False,
                                          header=not os.path.exists(T1B_KS_CSV))
                r = pd.DataFrame(rows).groupby("variant").NMI.mean()
                print(f"[A] {ds:24} k={k:3} ({f}K)  float {r['Float']:.4f}  "
                      f"rescore {r['Rescore(0.25)']:.4f}  "
                      f"bit-maj {r['Bit-maj']:.4f}   "
                      f"({time.perf_counter() - t_all:.0f}s)")
            del P

    # --------------------------- (B) Reddit labels --------------------------
    if do_reddit:
        store = dict(np.load(T1B_LAB)) if os.path.exists(T1B_LAB) else {}
        for mo in reddit_models:
            key_t = f"{mo}__truth"
            if key_t in store:
                print(f"[B] {mo}/Reddit already done, skip")
                continue
            P = _prep(mo, T1B_REDDIT)
            if P is None:
                print(f"[SKIP] {mo}/Reddit")
                continue
            K = P["K"]
            F, R = [], []
            for s in seeds:
                F.append(float_kmeans(P["emb"], K, s))
                a_fm, m_fm = floatmean_turbo(P["packed"], P["pw"], P["bits"],
                                             K, P["D"], s, T1B_T)
                R.append(boundary_rescore(P["emb"], a_fm, m_fm, T1B_RHO, K))
            store[key_t] = P["labels"]
            store[f"{mo}__float"] = np.stack(F)
            store[f"{mo}__rescore"] = np.stack(R)
            np.savez_compressed(T1B_LAB, **store)
            print(f"[B] {mo:15} Reddit labels saved "
                  f"({time.perf_counter() - t_all:.0f}s)")
            del P
    print(f"\nTier-1b finished in {time.perf_counter() - t_all:.0f}s. "
          f"Now call summarize_tier1b().")


# ---------------------------------------------------------------------------
def _paired(d, delta=T1B_DELTA):
    d = np.asarray(d, float)
    n, m = len(d), float(np.mean(d))
    s = float(np.std(d, ddof=1)) if n > 1 else 0.0
    if n < 2 or s == 0.0:
        return m, (1.0 if m == 0 else 0.0), (0.0 if abs(m) < delta else 1.0)
    se = s / math.sqrt(n)
    p_t = float(2 * stats.t.sf(abs(m / se), n - 1))
    p_tost = max(float(stats.t.sf((m + delta) / se, n - 1)),
                 float(stats.t.cdf((m - delta) / se, n - 1)))
    return m, p_t, p_tost


def _class_f1(truth, pred):
    """Per true class: F1 vs its best-matching predicted cluster."""
    classes = np.unique(truth)
    C = pd.crosstab(truth, pred).to_numpy()            # classes x clusters
    csize = C.sum(axis=1)
    psize = C.sum(axis=0)
    f1 = np.zeros(len(classes))
    for i in range(len(classes)):
        prec = C[i] / np.maximum(psize, 1)
        rec = C[i] / csize[i]
        f = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec + 1e-12), 0)
        f1[i] = f.max()
    return classes, csize, f1


def summarize_tier1b():
    out = []

    def say(s=""):
        print(s)
        out.append(s)

    say("=" * 76)
    say("TIER-1b DIGEST")
    say("=" * 76)

    # ------------------------------ (A) ------------------------------------
    if os.path.exists(T1B_KS_CSV):
        A = pd.read_csv(T1B_KS_CSV)
        say(f"\n[A] k != K  (model {A.model.iloc[0]}, {A.seed.nunique()} seeds; "
            f"gaps vs float at the SAME k; TOST Delta={T1B_DELTA})")
        say(f"  {'dataset':24}{'k':>5}{'var':>16}{'NMI gap%':>10}{'p_t':>8}"
            f"{'p_TOST':>8}{'ARI gap%':>10}{'SSE ratio':>10}")
        rows = []
        for (ds, f), g in A.groupby(["dataset", "kfactor"]):
            fl = g[g.variant == "Float"].set_index("seed")
            for v in ["Rescore(0.25)", "Float-mean", "Bit-maj"]:
                x = g[g.variant == v].set_index("seed").loc[fl.index]
                m, p_t, p_tost = _paired(x.NMI.values - fl.NMI.values)
                rows.append(dict(
                    dataset=ds, kfactor=f, k=int(g.k.iloc[0]), variant=v,
                    nmi_gap_pct=100 * np.mean((x.NMI.values - fl.NMI.values)
                                              / fl.NMI.values),
                    p_t=p_t, p_tost=p_tost,
                    ari_gap_pct=100 * np.mean((x.ARI.values - fl.ARI.values)
                                              / fl.ARI.values),
                    sse_ratio=float(np.mean(x.SSE.values / fl.SSE.values))))
                r = rows[-1]
                say(f"  {ds:24}{r['k']:5d}{v:>16}{r['nmi_gap_pct']:+10.2f}"
                    f"{p_t:8.3f}{p_tost:8.3f}{r['ari_gap_pct']:+10.2f}"
                    f"{r['sse_ratio']:10.4f}")
        R = pd.DataFrame(rows)
        R.to_csv("t1b_ksweep_summary.csv", index=False)
        say("\n  Rescore(0.25) by k-factor (median over datasets):")
        for f, g in R[R.variant == "Rescore(0.25)"].groupby("kfactor"):
            say(f"    k={f}K: NMI gap {g.nmi_gap_pct.median():+.2f}%  "
                f"SSE ratio {g.sse_ratio.median():.4f}  "
                f"TOST-equiv {int((g.p_tost < 0.05).sum())}/{len(g)}  "
                f"sig.worse {int(((g.p_t < 0.05) & (g.nmi_gap_pct < 0)).sum())}")
        say("  Bit-maj by k-factor (median over datasets):")
        for f, g in R[R.variant == "Bit-maj"].groupby("kfactor"):
            say(f"    k={f}K: NMI gap {g.nmi_gap_pct.median():+.2f}%  "
                f"SSE ratio {g.sse_ratio.median():.4f}")

    # ------------------------------ (B) ------------------------------------
    if os.path.exists(T1B_LAB):
        L = dict(np.load(T1B_LAB))
        models = sorted({k.split("__")[0] for k in L})
        crow = []
        for mo in models:
            truth = L[f"{mo}__truth"]
            for j in range(L[f"{mo}__float"].shape[0]):
                cl, cs, f_f = _class_f1(truth, L[f"{mo}__float"][j])
                _, _, f_r = _class_f1(truth, L[f"{mo}__rescore"][j])
                for c, n_c, a, b in zip(cl, cs, f_f, f_r):
                    crow.append(dict(model=mo, seed_idx=j, cls=int(c),
                                     size=int(n_c), f1_float=a, f1_rescore=b))
        Cdf = pd.DataFrame(crow)
        Cdf.to_csv("t1b_reddit_class.csv", index=False)
        agg = (Cdf.groupby(["model", "cls"])
               .agg(size=("size", "first"), f1_float=("f1_float", "mean"),
                    f1_rescore=("f1_rescore", "mean")).reset_index())
        agg["drop"] = agg.f1_rescore - agg.f1_float
        sz = agg.groupby("cls")["size"].first()
        say(f"\n[B] REDDIT PER-CLASS  ({len(models)} models, "
            f"{L[f'{models[0]}__float'].shape[0]} seeds, {len(sz)} classes)")
        say(f"  class size: min {sz.min()}  median {int(sz.median())}  "
            f"max {sz.max()}  (CV {sz.std() / sz.mean():.2f})")
        rho_all, p_all = stats.spearmanr(agg["size"], agg["drop"])
        say(f"  Spearman(class size, F1 rescore-float), pooled over models: "
            f"rho={rho_all:+.3f}  p={p_all:.3g}  (n={len(agg)})")
        for mo in models:
            g = agg[agg.model == mo]
            r_, p_ = stats.spearmanr(g["size"], g["drop"])
            say(f"    {mo:16} rho={r_:+.3f} p={p_:.3f}   "
                f"mean F1 drop {g['drop'].mean():+.4f}")
        q = pd.qcut(agg["size"], 3, labels=["small", "medium", "large"],
                    duplicates="drop")
        say("  mean F1 drop by class-size tercile: " + ", ".join(
            f"{t} {agg['drop'][q == t].mean():+.4f}" for t in q.cat.categories))
        rho_q, p_q = stats.spearmanr(agg["f1_float"], agg["drop"])
        say(f"  Spearman(float F1, drop): rho={rho_q:+.3f} p={p_q:.3g}  "
            f"(does the loss sit in classes float already finds hard?)")

    with open("t1b_digest.txt", "w") as fh:
        fh.write("\n".join(out))
    print("\nSaved t1b_digest.txt")
