"""
tier0_stats.py
=======================
Tier-0 statistics: NO new clustering runs. Everything is computed from
the CSVs the main experiments already produced:

    baselines_per_seed.csv   (model, dataset, variant, run, NMI, ARI, time_s)
    baselines_summary.csv    (per-cell means/std, gap_mean_pct, p_value, ...)

Run from the folder that holds them:

    python tier0_stats.py            # or: exec(open(...).read())

Produces (all CSV + one digest):
  t0_tost_all.csv        TOST + paired 95% CI, every variant vs Float, per cell
  t0_tost_summary.csv    counts per variant at Delta in {0.005, 0.01, 0.02}
  t0_quality_std_ari.csv per-cell NMI mean+-std and ARI mean+-std (main methods)
  t0_ari_gap.csv         rescore(0.25) - float ARI gap, paired CI + t-test
  t0_timing.csv          per-cell mean+-std wall-clock, speedups, FAISS ratio
  t0_bitident.csv        bit-maj vs FAISS-binary per-seed NMI/ARI identity
  t0_lodo.csv            leave-one-dataset/model-out choice of rho
  t0_reddit_rho.csv      gap vs rho per cell (boundary saturation evidence)
  t0_memory.csv          analytic peak working memory, as-submitted vs lean
  t0_digest.txt          every summary number in one place

Pre-registered equivalence margin (state it BEFORE reading results):
  DELTA = 0.01 absolute NMI  (~ one seed-to-seed std, 0.006-0.014; ~2% rel.)
  TOST at alpha = 0.05  <=>  the 90% CI of the paired gap lies inside +-DELTA.
"""
import math
import re
import sys
import numpy as np
import pandas as pd
from scipy import stats

PER_SEED = "baselines_per_seed.csv"
SUMMARY = "baselines_summary.csv"

DELTA = 0.01                      # primary pre-registered margin (abs NMI)
DELTA_GRID = [0.005, 0.01, 0.02]  # sensitivity
ALPHA = 0.05
RHO_MAIN = 0.25
EPS_GRID = [0.0, 0.10, 0.20, 0.25]  # LODO tolerance in percentage points

_digest = []


def say(s=""):
    print(s)
    _digest.append(s)


# ---------------------------------------------------------------------------
# Variant-name helpers (tolerant to small naming differences)
# ---------------------------------------------------------------------------
def find_variant(variants, pattern):
    """Return the unique variant name matching regex `pattern`, else None."""
    hits = [v for v in variants if re.search(pattern, v, flags=re.I)]
    return hits[0] if hits else None


def rescore_name(variants, rho):
    for v in variants:
        m = re.search(r"rescore\s*r\s*=\s*([0-9.]+)", v, flags=re.I)
        if m and abs(float(m.group(1)) - rho) < 1e-9:
            return v
    return None


def rescore_rhos(variants):
    out = {}
    for v in variants:
        m = re.search(r"rescore\s*r\s*=\s*([0-9.]+)", v, flags=re.I)
        if m:
            out[float(m.group(1))] = v
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def paired_stats(d, delta):
    """d = method - float (paired by seed). Returns dict with mean, CIs,
    two-sided paired t p-value, TOST p-value and a verdict."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    m = float(d.mean())
    s = float(d.std(ddof=1)) if n > 1 else 0.0
    df = n - 1
    if s == 0.0 or not np.isfinite(s):
        # zero-variance difference (e.g. identical partitions every seed)
        ci95 = (m, m)
        ci90 = (m, m)
        p_two = 1.0 if m == 0.0 else 0.0
        p_tost = 0.0 if abs(m) < delta else 1.0
    else:
        se = s / math.sqrt(n)
        q975 = stats.t.ppf(0.975, df)
        q95 = stats.t.ppf(0.95, df)
        ci95 = (m - q975 * se, m + q975 * se)
        ci90 = (m - q95 * se, m + q95 * se)
        p_two = float(2 * stats.t.sf(abs(m / se), df))
        # H01: mean <= -delta   -> reject if (m+delta)/se large
        p1 = float(stats.t.sf((m + delta) / se, df))
        # H02: mean >= +delta   -> reject if (m-delta)/se very negative
        p2 = float(stats.t.cdf((m - delta) / se, df))
        p_tost = max(p1, p2)
    equiv = p_tost < ALPHA
    differ = p_two < ALPHA
    if equiv and not differ:
        verdict = "equivalent"
    elif equiv and differ:
        verdict = "equivalent (tiny but nonzero diff)"
    elif differ and m < 0:
        verdict = "significantly worse"
    elif differ and m > 0:
        verdict = "significantly better"
    else:
        verdict = "inconclusive"
    return dict(n=n, mean_diff=m, sd_diff=s,
                ci95_lo=ci95[0], ci95_hi=ci95[1],
                ci90_lo=ci90[0], ci90_hi=ci90[1],
                p_paired_t=p_two, p_tost=p_tost,
                equivalent=equiv, verdict=verdict)


def aligned(ps, model, dataset, var_a, var_b, col):
    """Per-seed arrays for two variants in one cell, aligned on `run`."""
    a = ps[(ps.model == model) & (ps.dataset == dataset) & (ps.variant == var_a)]
    b = ps[(ps.model == model) & (ps.dataset == dataset) & (ps.variant == var_b)]
    j = a[["run", col]].merge(b[["run", col]], on="run", suffixes=("_a", "_b"))
    j = j.sort_values("run")
    return j[f"{col}_a"].to_numpy(float), j[f"{col}_b"].to_numpy(float)


# ---------------------------------------------------------------------------
# 1. TOST + CIs, every variant vs Float
# ---------------------------------------------------------------------------
def section_tost(ps, cells, variants, ref):
    say("=" * 74)
    say(f"[1] EQUIVALENCE: TOST + paired CIs vs {ref}  "
        f"(pre-registered Delta = {DELTA} abs NMI, alpha = {ALPHA})")
    say("=" * 74)
    rows = []
    for (model, dataset) in cells:
        for v in variants:
            if v == ref:
                continue
            x, f = aligned(ps, model, dataset, v, ref, "NMI")
            if len(x) < 2:
                continue
            for dlt in DELTA_GRID:
                r = paired_stats(x - f, dlt)
                rel = (x - f) / f
                rows.append(dict(model=model, dataset=dataset, variant=v,
                                 delta=dlt, float_NMI=f.mean(),
                                 method_NMI=x.mean(),
                                 rel_gap_pct=100 * rel.mean(), **r))
    tost = pd.DataFrame(rows)
    tost.to_csv("t0_tost_all.csv", index=False)

    summ = (tost.groupby(["variant", "delta", "verdict"]).size()
            .unstack(fill_value=0).reset_index())
    summ.to_csv("t0_tost_summary.csv", index=False)

    rs = rescore_name(variants, RHO_MAIN)
    if rs is None:
        say("!! rescore r=0.25 variant not found"); return tost
    say(f"\nPrimary method: {rs}")
    for dlt in DELTA_GRID:
        sub = tost[(tost.variant == rs) & (tost.delta == dlt)]
        vc = sub.verdict.value_counts().to_dict()
        say(f"  Delta={dlt:<6} TOST-equivalent: {int(sub.equivalent.sum())}/"
            f"{len(sub)}   verdicts: {vc}")
    p = tost[(tost.variant == rs) & (tost.delta == DELTA)].copy()
    say(f"\n  Per-cell paired gap (rescore - float), Delta={DELTA}:")
    say(f"  {'model':16}{'dataset':26}{'meanDiff':>9}{'95% CI':>22}"
        f"{'p_t':>8}{'p_TOST':>8}  verdict")
    for _, r in p.iterrows():
        say(f"  {r.model:16}{r.dataset:26}{r.mean_diff:+9.4f}"
            f"  [{r.ci95_lo:+.4f}, {r.ci95_hi:+.4f}]"
            f"{r.p_paired_t:8.3f}{r.p_tost:8.3f}  {r.verdict}")
    say(f"\n  95% CI half-width: median {np.median((p.ci95_hi-p.ci95_lo)/2):.4f}"
        f", max {((p.ci95_hi-p.ci95_lo)/2).max():.4f}  (abs NMI)")
    say(f"  Cells whose 95% CI lies entirely within +-{DELTA}: "
        f"{int(((p.ci95_lo > -DELTA) & (p.ci95_hi < DELTA)).sum())}/{len(p)}")
    say(f"  Worst 95% CI lower bound: {p.ci95_lo.min():+.4f} "
        f"({p.loc[p.ci95_lo.idxmin(), 'model']}/"
        f"{p.loc[p.ci95_lo.idxmin(), 'dataset']})")

    # consistency with paper's p-values (sanity)
    say(f"  (sanity) cells with paired-t p>0.05: "
        f"{int((p.p_paired_t > 0.05).sum())}/{len(p)}  "
        f"<- should match the paper's 14/20")

    say("\n  Other variants at Delta=0.01 (TOST-equivalent cells):")
    for v in variants:
        if v in (ref,):
            continue
        sub = tost[(tost.variant == v) & (tost.delta == DELTA)]
        if len(sub):
            say(f"    {v:28} {int(sub.equivalent.sum()):2d}/{len(sub)}   "
                f"median abs gap {sub.mean_diff.median():+.4f}")
    return tost


# ---------------------------------------------------------------------------
# 2. Std + ARI
# ---------------------------------------------------------------------------
def section_std_ari(ps, sm, cells, variants, ref):
    say("\n" + "=" * 74)
    say("[2] PER-CELL UNCERTAINTY (std over 8 seeds) AND ARI")
    say("=" * 74)
    main = [ref,
            find_variant(variants, r"bit-?maj"),
            find_variant(variants, r"float-?mean"),
            rescore_name(variants, RHO_MAIN),
            find_variant(variants, r"faiss-?float"),
            find_variant(variants, r"faiss-?bin")]
    main = [m for m in main if m]
    rows = []
    for (model, dataset) in cells:
        for v in main:
            c = ps[(ps.model == model) & (ps.dataset == dataset)
                   & (ps.variant == v)]
            if not len(c):
                continue
            rows.append(dict(model=model, dataset=dataset, variant=v,
                             NMI_mean=c.NMI.mean(), NMI_std=c.NMI.std(ddof=1),
                             ARI_mean=c.ARI.mean() if "ARI" in c else np.nan,
                             ARI_std=c.ARI.std(ddof=1) if "ARI" in c else np.nan))
    q = pd.DataFrame(rows)
    q.to_csv("t0_quality_std_ari.csv", index=False)
    for v in main:
        s = q[q.variant == v]
        say(f"  {v:28} NMI std median {s.NMI_std.median():.4f} "
            f"[{s.NMI_std.min():.4f}-{s.NMI_std.max():.4f}]   "
            f"ARI mean median {s.ARI_mean.median():.4f}")

    # ARI gap for rescore vs float
    rs = rescore_name(variants, RHO_MAIN)
    if rs and "ARI" in ps:
        arows = []
        for (model, dataset) in cells:
            x, f = aligned(ps, model, dataset, rs, ref, "ARI")
            if len(x) < 2:
                continue
            r = paired_stats(x - f, DELTA)
            arows.append(dict(model=model, dataset=dataset,
                              float_ARI=f.mean(), rescore_ARI=x.mean(),
                              rel_gap_pct=100 * ((x - f) / f).mean(),
                              mean_diff=r["mean_diff"],
                              ci95_lo=r["ci95_lo"], ci95_hi=r["ci95_hi"],
                              p_paired_t=r["p_paired_t"]))
        a = pd.DataFrame(arows)
        a.to_csv("t0_ari_gap.csv", index=False)
        say(f"\n  ARI, rescore(0.25) vs float: median rel gap "
            f"{a.rel_gap_pct.median():+.2f}%  (mean {a.rel_gap_pct.mean():+.2f}%),"
            f" paired-t p>0.05 on {int((a.p_paired_t > 0.05).sum())}/{len(a)}")
        bm = find_variant(variants, r"bit-?maj")
        if bm:
            g = []
            for (model, dataset) in cells:
                x, f = aligned(ps, model, dataset, bm, ref, "ARI")
                if len(x):
                    g.append(100 * ((x - f) / f).mean())
            say(f"  ARI, bit-maj vs float: median rel gap {np.median(g):+.2f}%"
                f"  (worst {min(g):+.2f}%)")


# ---------------------------------------------------------------------------
# 3. Timing (correct protocol: mean over 8 seeded runs, after JIT warmup)
# ---------------------------------------------------------------------------
def section_timing(ps, cells, variants, ref):
    say("\n" + "=" * 74)
    say("[3] TIMING  (real data: ONE timed run per seed, 8 seeds, after Numba"
        " warmup;\n    speedup = mean(float time) / mean(method time))")
    say("=" * 74)
    bm = find_variant(variants, r"bit-?maj")
    rs = rescore_name(variants, RHO_MAIN)
    fb = find_variant(variants, r"faiss-?bin")
    ff = find_variant(variants, r"faiss-?float")
    rows = []
    for (model, dataset) in cells:
        c = ps[(ps.model == model) & (ps.dataset == dataset)]
        tf = c[c.variant == ref].time_s.to_numpy(float)
        if not len(tf):
            continue
        row = dict(model=model, dataset=dataset,
                   float_t_mean=tf.mean(), float_t_std=tf.std(ddof=1))
        for tag, v in [("bitmaj", bm), ("rescore", rs), ("faissbin", fb),
                       ("faissfloat", ff)]:
            if not v:
                continue
            t = c[c.variant == v].time_s.to_numpy(float)
            if not len(t):
                continue
            row[f"{tag}_t_mean"] = t.mean()
            row[f"{tag}_t_std"] = t.std(ddof=1)
            row[f"{tag}_cv"] = t.std(ddof=1) / t.mean()
            row[f"{tag}_speedup"] = tf.mean() / t.mean()
        if "bitmaj_t_mean" in row and "faissbin_t_mean" in row:
            row["bitmaj_over_faissbin"] = (row["faissbin_t_mean"]
                                           / row["bitmaj_t_mean"])
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv("t0_timing.csv", index=False)
    for tag in ["bitmaj", "rescore", "faissbin", "faissfloat"]:
        col = f"{tag}_speedup"
        if col in t:
            say(f"  {tag:11} speedup vs float: min {t[col].min():.2f}x  "
                f"median {t[col].median():.2f}x  max {t[col].max():.2f}x   "
                f"time CV median {t[f'{tag}_cv'].median():.3f}")
    if "bitmaj_over_faissbin" in t:
        say(f"  bit-maj vs FAISS-binary (same algorithm): "
            f"{t.bitmaj_over_faissbin.min():.2f}-"
            f"{t.bitmaj_over_faissbin.max():.2f}x  "
            f"(median {t.bitmaj_over_faissbin.median():.2f}x)")
    say(f"  float time CV median {(t.float_t_std/t.float_t_mean).median():.3f}"
        f"  <- run-to-run timing variability")


# ---------------------------------------------------------------------------
# 4. Bit-identity: bit-maj vs FAISS-binary
# ---------------------------------------------------------------------------
def section_bitident(ps, cells, variants):
    say("\n" + "=" * 74)
    say("[4] IS FAISS-BINARY OUTPUT IDENTICAL TO OUR BIT-MAJORITY?")
    say("=" * 74)
    bm = find_variant(variants, r"bit-?maj")
    fb = find_variant(variants, r"faiss-?bin")
    if not (bm and fb):
        say("  (variants missing)"); return
    rows = []
    for (model, dataset) in cells:
        a, b = aligned(ps, model, dataset, bm, fb, "NMI")
        a2, b2 = aligned(ps, model, dataset, bm, fb, "ARI") \
            if "ARI" in ps else (a, b)
        if not len(a):
            continue
        rows.append(dict(model=model, dataset=dataset, n=len(a),
                         nmi_identical=bool(np.array_equal(a, b)),
                         ari_identical=bool(np.array_equal(a2, b2)),
                         nmi_maxabs=float(np.abs(a - b).max()),
                         ari_maxabs=float(np.abs(a2 - b2).max())))
    r = pd.DataFrame(rows)
    r.to_csv("t0_bitident.csv", index=False)
    both = int((r.nmi_identical & r.ari_identical).sum())
    say(f"  cells with identical per-seed NMI AND ARI on all seeds: "
        f"{both}/{len(r)}")
    say(f"  max |dNMI| over all cells/seeds: {r.nmi_maxabs.max():.2e}, "
        f"max |dARI|: {r.ari_maxabs.max():.2e}")
    say("  (identical NMI+ARI on every seed is strong evidence the partitions "
        "are identical;\n   a strict proof needs the saved labels.)")


# ---------------------------------------------------------------------------
# 5. Out-of-sample choice of rho (leave-one-dataset-out / model-out)
# ---------------------------------------------------------------------------
def gap_matrix(ps, sm, cells, variants, ref):
    rhos = rescore_rhos(variants)
    rows = []
    for (model, dataset) in cells:
        for rho, v in rhos.items():
            x, f = aligned(ps, model, dataset, v, ref, "NMI")
            if len(x):
                rows.append(dict(model=model, dataset=dataset, rho=rho,
                                 gap_pct=100 * ((x - f) / f).mean()))
    return pd.DataFrame(rows), list(rhos)


def choose_rho(train, rhos, eps):
    med = train.groupby("rho").gap_pct.median().reindex(rhos)
    best = med.max()          # gaps are mostly negative: higher is better
    for r in rhos:            # smallest rho within eps of the best
        if med[r] >= best - eps:
            return r, med
    return rhos[-1], med


def section_lodo(G, rhos):
    say("\n" + "=" * 74)
    say("[5] OUT-OF-SAMPLE CHOICE OF rho  (rule: smallest rho whose median "
        "gap on the\n    TRAINING cells is within eps pp of the best rho; "
        "eps=0 is plain argmax)")
    say("=" * 74)
    allmed = G.groupby("rho").gap_pct.median()
    say("  all-cell median gap by rho: " +
        ", ".join(f"{r}: {allmed[r]:+.2f}%" for r in rhos))
    rows = []
    for unit in ["dataset", "model"]:
        for held in sorted(G[unit].unique()):
            tr, te = G[G[unit] != held], G[G[unit] == held]
            temed = te.groupby("rho").gap_pct.median()
            oracle_r = temed.idxmax()
            for eps in EPS_GRID:
                r, _ = choose_rho(tr, rhos, eps)
                rows.append(dict(split=f"leave-one-{unit}-out", held_out=held,
                                 eps_pp=eps, chosen_rho=r,
                                 heldout_gap_at_chosen=temed[r],
                                 heldout_oracle_rho=oracle_r,
                                 heldout_gap_at_oracle=temed[oracle_r],
                                 regret_pp=temed[oracle_r] - temed[r]))
    L = pd.DataFrame(rows)
    L.to_csv("t0_lodo.csv", index=False)
    for unit in ["dataset", "model"]:
        for eps in EPS_GRID:
            s = L[(L.split == f"leave-one-{unit}-out") & (L.eps_pp == eps)]
            picks = s.chosen_rho.value_counts().to_dict()
            say(f"  LO-{unit[:5]}O eps={eps:<4} chosen rho: {picks}   "
                f"held-out regret vs oracle: median {s.regret_pp.median():.2f}"
                f" pp, max {s.regret_pp.max():.2f} pp")
    return L


# ---------------------------------------------------------------------------
# 6. Reddit: does the gap close as rho grows? (boundary vs structural loss)
# ---------------------------------------------------------------------------
def section_reddit(G, rhos):
    say("\n" + "=" * 74)
    say("[6] GAP vs rho PER DATASET  (if the loss were at the boundary, more "
        "rescoring\n    would keep closing it; a plateau means the residual is "
        "structural)")
    say("=" * 74)
    G.pivot_table(index=["dataset", "model"], columns="rho",
                  values="gap_pct").to_csv("t0_reddit_rho.csv")
    lo, hi = RHO_MAIN, max(rhos)
    for ds in sorted(G.dataset.unique()):
        d = G[G.dataset == ds].pivot_table(index="model", columns="rho",
                                           values="gap_pct")
        rec = (d[hi] - d[lo])                  # pp recovered beyond 0.25
        say(f"  {ds:26} median gap: " +
            "  ".join(f"r{r}={d[r].median():+.2f}" for r in rhos) +
            f"   | extra recovery {lo}->{hi}: median {rec.median():+.2f} pp")
    say("  -> compare Reddit's residual at the largest rho with the others.")


# ---------------------------------------------------------------------------
# 7. Analytic peak working memory
# ---------------------------------------------------------------------------
def mem_rows(N, D, k, rho=RHO_MAIN, chunk=8192):
    GB = 1e9
    packed = N * D / 8                 # uint8 packed sign bits
    unpacked = N * D                   # uint8 {0,1} array used by delta_update
    f32 = 4 * N * D                    # float32 embeddings
    i8 = N * D                         # int8 codes (+ D float scales)
    assign = 8 * N                     # int64 assignments
    vecN = 4 * N                       # one float32 per point (dist/margin)
    acc = 8 * k * D + 8 * k            # int64 bit-sum accumulators + counts
    cent_f = 4 * k * D                 # float centroids
    lut = 4 * k * (D // 8) * 256       # LUT-ADC tables (float32)
    chunk_f = 4 * chunk * D            # one float32 chunk buffer
    dist_blk = 4 * chunk * k           # chunked distance block

    out = []

    def add(method, mode, parts):
        tot = sum(parts.values())
        out.append(dict(N=N, D=D, k=k, method=method, mode=mode,
                        total_GB=tot / GB,
                        **{f"{p}_GB": v / GB for p, v in parts.items()}))

    # float Lloyd
    add("float Lloyd", "lean", dict(data=f32, centroids=cent_f,
                                    assign=assign, work=dist_blk))
    # bit-majority
    add("bit-majority", "as-submitted",
        dict(data=packed + unpacked, accum=acc, assign=assign + vecN))
    add("bit-majority", "lean (packed delta)",
        dict(data=packed, accum=acc, assign=assign + vecN))
    # float-mean (+ shortlist), no rescoring
    fm_parts = dict(data=packed, accum=acc + cent_f, lut=lut,
                    assign=assign + 2 * vecN)
    add("float-mean", "lean (packed delta)", fm_parts)
    # rescoring, float retained
    add("rescore (float retained)", "as-submitted",
        dict(data=packed + unpacked + f32, accum=acc + 2 * cent_f, lut=lut,
             assign=assign + 2 * vecN))
    add("rescore (float retained)", "lean, float in RAM",
        dict(data=packed + f32, accum=acc + 2 * cent_f, lut=lut,
             assign=assign + 2 * vecN))
    # rescoring, int8 retained
    add("rescore (int8 retained)", "as-submitted (dequantized f32)",
        dict(data=packed + unpacked + f32, accum=acc + 2 * cent_f, lut=lut,
             assign=assign + 2 * vecN))
    add("rescore (int8 retained)", "lean, int8 in RAM",
        dict(data=packed + i8 + 4 * D, accum=acc + 2 * cent_f, lut=lut,
             assign=assign + 2 * vecN, work=chunk_f))
    add("rescore (int8 retained)", "lean, int8 streamed from disk",
        dict(data=packed, accum=acc + 2 * cent_f, lut=lut,
             assign=assign + 2 * vecN, work=chunk_f))
    return out


def section_memory():
    say("\n" + "=" * 74)
    say("[7] ANALYTIC PEAK WORKING MEMORY (RAM), excl. interpreter/libraries")
    say("    'as-submitted' = what the released code holds; 'lean' = minimum "
        "the\n    algorithm needs (Tier-1 will implement + measure RSS).")
    say("=" * 74)
    rows = []
    for (N, D) in [(11314, 1024), (1_000_000, 768), (1_000_000, 1024)]:
        for k in [20, 100, 500]:
            rows += mem_rows(N, D, k)
    M = pd.DataFrame(rows)
    M.to_csv("t0_memory.csv", index=False)
    sel = M[(M.N == 1_000_000) & (M.D == 1024) & (M.k == 100)]
    fl = float(sel[sel.method == "float Lloyd"].total_GB.iloc[0])
    say(f"  N=1M, D=1024, k=100:")
    for _, r in sel.iterrows():
        say(f"    {r.method:26} {r['mode']:32} {r.total_GB:7.3f} GB   "
            f"({fl / r.total_GB:5.1f}x smaller than float)")
    say("  Persistent (on-disk) footprint, same N/D: float 4.10 GB; binary "
        "index 0.13 GB;\n  binary+int8 (int8-rescore inputs) 1.15 GB.")


# ---------------------------------------------------------------------------
def main():
    try:
        ps = pd.read_csv(PER_SEED)
    except FileNotFoundError:
        sys.exit(f"!! {PER_SEED} not found (run from the results folder)")
    try:
        sm = pd.read_csv(SUMMARY)
    except FileNotFoundError:
        sm = None
        print(f"(note: {SUMMARY} not found; using per-seed data only)")

    variants = list(ps.variant.unique())
    ref = find_variant(variants, r"^float$") or "Float"
    cells = (ps[["model", "dataset"]].drop_duplicates()
             .itertuples(index=False, name=None))
    cells = list(cells)
    say(f"Loaded {len(ps)} per-seed rows, {len(cells)} cells, "
        f"variants: {variants}")
    say(f"Reference: '{ref}'.  Pre-registered Delta = {DELTA} abs NMI.\n")

    section_tost(ps, cells, variants, ref)
    section_std_ari(ps, sm, cells, variants, ref)
    section_timing(ps, cells, variants, ref)
    section_bitident(ps, cells, variants)
    G, rhos = gap_matrix(ps, sm, cells, variants, ref)
    if len(rhos) >= 2:
        section_lodo(G, rhos)
        section_reddit(G, rhos)
    section_memory()

    with open("t0_digest.txt", "w") as fh:
        fh.write("\n".join(_digest))
    print("\nSaved t0_*.csv and t0_digest.txt")


if __name__ == "__main__":
    main()
