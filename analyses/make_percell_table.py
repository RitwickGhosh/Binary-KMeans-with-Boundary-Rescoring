r"""
make_percell_table.py
=====================
Builds Appendix Table "Per-configuration NMI (mean +- std), ARI and wall-clock"
(paper Appendix A, Table 9) from the per-seed results file written by
run_all_v2 in priorwork_baselines.py.

Usage (from the repository root, after the baselines stage):
    python analyses/make_percell_table.py baselines_per_seed.csv tab_percell.tex

Expected columns: model, dataset, variant, run, NMI, ARI, time_s
Variants used: 'Float', 'Bin (bit-maj)', 'Bin (rescore r=0.25)'
Only the original 8 seeds are used (the timings in the paper are over these).
"""
import sys
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "baselines_per_seed.csv"
DST = sys.argv[2] if len(sys.argv) > 2 else "tab_percell.tex"

VARIANTS = {"Float": "fl", "Bin (bit-maj)": "bm", "Bin (rescore r=0.25)": "rs"}
MODELS = [("minilm", "MiniLM"), ("gemma", "Gemma"), ("qwen", "Qwen3"),
          ("bge", "BGE-M3"), ("mxbai", "mxbai")]
DATASETS = [("20news", "20NG"), ("arxiv", "Arxiv"), ("stack", "StackEx"),
            ("reddit", "Reddit")]


def short(name, table):
    low = str(name).lower().replace(" ", "")
    for key, label in table:
        if key in low:
            return label
    raise ValueError(f"unrecognised name: {name!r}")


df = pd.read_csv(SRC)
need = {"model", "dataset", "variant", "run", "NMI", "ARI", "time_s"}
missing = need - set(df.columns)
if missing:
    sys.exit(f"missing columns in {SRC}: {sorted(missing)}")

df = df[df["variant"].isin(VARIANTS)].copy()
df["m"] = df["model"].map(lambda x: short(x, MODELS))
df["d"] = df["dataset"].map(lambda x: short(x, DATASETS))
df["v"] = df["variant"].map(VARIANTS)

# keep the first 8 runs per (cell, variant): the original seeds
df = df.sort_values("run")
df = df.groupby(["m", "d", "v"], group_keys=False).head(8)

g = df.groupby(["d", "m", "v"]).agg(nmi=("NMI", "mean"), sd=("NMI", "std"),
                                     ari=("ARI", "mean"), t=("time_s", "mean"),
                                     n=("NMI", "size"))
ns = sorted(set(g["n"]))
print("runs per (cell, variant):", ns)
if ns != [8]:
    print("WARNING: expected exactly 8 runs per cell and variant; check the input.")


def cell(d, m, v, col, fmt):
    try:
        return fmt.format(g.loc[(d, m, v), col])
    except KeyError:
        return "---"


lines = []
lines.append(r"\begin{table*}[t]")
lines.append(r"\centering")
lines.append(r"\footnotesize")
lines.append(r"\caption{Per-configuration results over the original $8$ seeds: "
             r"NMI (mean$\pm$std), mean ARI, and mean end-to-end wall-clock "
             r"(one timed run per seed after JIT warm-up).}")
lines.append(r"\label{tab:percell}")
lines.append(r"\begin{tabular}{llccccccc}")
lines.append(r"\toprule")
lines.append(r" & & \multicolumn{3}{c}{NMI (mean$\pm$std)} & "
             r"\multicolumn{2}{c}{ARI} & \multicolumn{2}{c}{Time (s)} \\")
lines.append(r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}")
lines.append(r"Dataset & Model & Float & Rescore & Bit-maj & Float & Rescore "
             r"& Float & Rescore / Bit-maj \\")
lines.append(r"\midrule")
for di, (_, d) in enumerate(DATASETS):
    for mi, (_, m) in enumerate(MODELS):
        lead = rf"\multirow{{5}}{{*}}{{{d}}}" if mi == 0 else ""
        nmis = [cell(d, m, v, "nmi", "{:.3f}") + r"$\pm$" + cell(d, m, v, "sd", "{:.3f}")
                for v in ("fl", "rs", "bm")]
        aris = [cell(d, m, v, "ari", "{:.3f}") for v in ("fl", "rs")]
        tf = cell(d, m, "fl", "t", "{:.2f}")
        trb = cell(d, m, "rs", "t", "{:.2f}") + " / " + cell(d, m, "bm", "t", "{:.2f}")
        lines.append(f" {lead} & {m} & " + " & ".join(nmis) + " & " +
                     " & ".join(aris) + f" & {tf} & {trb} \\\\")
    if di < len(DATASETS) - 1:
        lines.append(r"\midrule")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table*}")

with open(DST, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote {DST}")
