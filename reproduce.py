#!/usr/bin/env python3
"""
reproduce.py — one-command driver for the full experimental pipeline.

Everything now lives in two exec-chained files instead of three:

  * priorwork_baselines.py  — the base module. Defines the pc64/SWAR-popcount
    kernels, our methods (float Lloyd, bit-majority, float-mean LUT-ADC,
    boundary rescoring), the loaders/config, AND the prior-work baselines
    (FAISS / PQk-means / Bk-means / BRB). Its `run_all_v2` recomputes the same
    core variants as the old `multiseed_numba_turbo.run_all` and adds the
    baselines on top, so it is a strict superset — the merged `run_all_v2` is
    the single benchmark harness.
  * scaling_benchmark.py / int8_compare.py — extra studies that reuse the
    base module's kernels and loaders.

This driver loads the base module once per stage into a shared namespace and
then calls the top-level entry points explicitly.

PREREQUISITE — build the caches once (GPU recommended):

    python prepare_data.py

Then run everything (CPU):

    python reproduce.py --stage all                       # corrected final pass
    python reproduce.py --stage all --final-pass single   # paper's tables, exactly

Or a single stage:

    python reproduce.py --stage baselines            # (1)+(2) our methods +
                                                      #   prior-work baselines
    python reproduce.py --stage baselines-shortlist  # (3) popcount shortlist
                                                      #   float-mean iterations
    python reproduce.py --stage scaling              # (2/3) synthetic to 1M
    python reproduce.py --stage int8                 # int8: (A) int8-vs-float
                                                      #   clustering, (B) int8
                                                      #   vs float rescoring,
                                                      #   (C) synthetic rescore
                                                      #   scaling to 1M points

Notes
-----
* Every invocation is a fresh process, so `priorwork_baselines.py` is always
  loaded first to define the shared kernels/loaders/methods/baselines.
* Setting `__name__ = "__reproduce__"` prevents the scripts' `__main__` guards
  (and priorwork's default consolidated run) from auto-firing — we call the
  entry points ourselves. `int8_compare.py` no longer runs anything on load
  (its calls are commented out), so the int8 stage exec-loads it and then
  invokes `run_int8(cells="all")`, `run_int8_rescore(cells="all")`, and
  `run_int8_rescore_scaling()`.
* The exact and shortlist runs write the same filenames; the
  `baselines-shortlist` stage renames its outputs to `*_shortlist.*` to avoid
  clobbering the exact run.
* Running `python priorwork_baselines.py` directly is equivalent to the
  `baselines-shortlist` stage: run_all_v2(cells="all", shortlist_T=16).
* The base module still exposes `run_all(...)` (our-methods-only harness) if
  you want the Contribution-1 appendix table (multiseed_turbo_appendix.tex);
  it is not wired as a default stage because `run_all_v2` already covers it.
"""
import argparse
import os
import sys

SHORTLIST_T = 16
FINAL_PASS = "converge"     # set from --final-pass in main()

# Shared namespace so exec-chained scripts see each other's definitions.
NS = {"__name__": "__reproduce__"}


def _exec(path):
    print(f"\n{'#' * 72}\n# exec {path}\n{'#' * 72}", flush=True)
    if not os.path.exists(path):
        sys.exit(f"ERROR: {path} not found. Run from the repository root, and "
                 f"ensure the data-prep script is saved as 'prepare_data.py'.")
    with open(path) as f:
        exec(compile(f.read(), path, "exec"), NS)


def _load_base():
    """Defines pc64 kernels, our methods, loaders, run_all, run_all_v2, SEEDS,
    and the prior-work baselines — the single self-contained base module."""
    _exec("priorwork_baselines.py")
    NS["FINAL_PASS"] = FINAL_PASS          # "single" reproduces the paper's tables
    print(f"  FINAL_PASS = {FINAL_PASS!r}")


def _rename(src_dst):
    for src, dst in src_dst:
        if os.path.exists(src):
            os.replace(src, dst)
            print(f"  renamed {src} -> {dst}")


def stage_baselines():
    _load_base()
    print("\n>>> [Contributions 1 & 2] Our methods (Float, bit-maj, "
          "float-mean, rescore) + prior-work baselines (FAISS / PQk-means / "
          "Bk-means / BRB), exact float-mean, 20 cells x 8 seeds")
    NS["run_all_v2"](cells="all")


def stage_baselines_shortlist():
    _load_base()
    print(f"\n>>> [Contribution 3] Same superset with the popcount shortlist "
          f"T={SHORTLIST_T} for the float-mean iterations (exact final pass)")
    NS["run_all_v2"](cells="all", shortlist_T=SHORTLIST_T)
    _rename([
        ("baselines_per_seed.csv", "baselines_per_seed_shortlist.csv"),
        ("baselines_summary.csv",  "baselines_summary_shortlist.csv"),
        ("baselines_table.tex",    "baselines_table_shortlist.tex"),
    ])


def stage_scaling():
    _load_base()
    _exec("scaling_benchmark.py")
    print("\n>>> [Contribution 2/3] Synthetic scaling study to 1M points")
    NS["run_scaling"]()


def stage_int8():
    _load_base()
    _exec("int8_compare.py")   # defines run_int8 + run_int8_rescore
                               #   + run_int8_rescore_scaling (no auto-run)
    print("\n>>> [int8 A] int8 vs float clustering (reference regime)")
    NS["run_int8"](cells="all")
    print("\n>>> [int8 B] int8 rescoring vs float rescoring (rho sweep)")
    NS["run_int8_rescore"](cells="all")
    print("\n>>> [int8 C] synthetic scaling: int8 vs float rescore pipeline to 1M")
    NS["run_int8_rescore_scaling"]()


STAGES = {
    "baselines": stage_baselines,
    "baselines-shortlist": stage_baselines_shortlist,
    "scaling": stage_scaling,
    "int8": stage_int8,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all",
                    choices=["all"] + list(STAGES),
                    help="which stage to run (default: all)")
    ap.add_argument("--final-pass", default="converge",
                    choices=["converge", "single"],
                    help="float-mean final pass: 'converge' (default) iterates "
                         "the exact pass to a fixed point; 'single' reproduces "
                         "the paper's tables exactly")
    args = ap.parse_args()
    global FINAL_PASS
    FINAL_PASS = args.final_pass

    if args.stage == "all":
        order = ["baselines", "baselines-shortlist", "scaling", "int8"]
        for name in order:
            print(f"\n{'=' * 72}\n=== STAGE: {name} ===\n{'=' * 72}")
            STAGES[name]()
            # fresh namespace per stage keeps the exact/shortlist output
            # filenames from interfering and mirrors separate invocations
            NS.clear()
            NS["__name__"] = "__reproduce__"
    else:
        STAGES[args.stage]()

    print("\nDone. Result CSV / TeX files are in the repository root.")


if __name__ == "__main__":
    main()
