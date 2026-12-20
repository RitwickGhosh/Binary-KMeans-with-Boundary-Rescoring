"""Load the experiment harness into a namespace without triggering any __main__ block.

Usage (from the repository root, e.g. in a notebook):
    exec(open("analyses/load_harness.py").read())
    load_harness(globals())
"""
import os


def load_harness(g, files=("multiseed_numba_turbo.py", "priorwork_baselines.py")):
    old = g.get("__name__", "__main__")
    g["__name__"] = "harness"
    try:
        for f in files:                      # missing files are skipped (repo has only the second)
            if os.path.exists(f):
                exec(open(f).read(), g)
                print("loaded", f)
    finally:
        g["__name__"] = old
    need = ["warmup", "assign_pc64", "floatmean_turbo", "boundary_rescore", "SEEDS"]
    print("missing:", [n for n in need if n not in g] or "none",
          "| FAISS_OK =", g.get("FAISS_OK"))
