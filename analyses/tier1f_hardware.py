"""
tier1f_hardware.py
==================
Why is FAISS-float ~3.5x faster than in the original (July) runs, while our
own methods reproduce? Hypothesis: the instance upgrade (newer CPU with
AVX-512 and/or more cores) helps FAISS-float far more than the others.

Each configuration runs in a FRESH process (these settings must be fixed
before the libraries load), times the methods on a few cells with a fixed
seed, and compares against the original timings in t0_timing.csv.

    exec(open('tier1f_hardware.py').read())
    print(open('/proc/cpuinfo').read().split('\\n\\n')[0])   # optional: CPU info
    run_hardware_sim()                # ~20-30 min -> t1f_hardware.csv, t1f_digest.txt

A configuration "reproduces the original" if FAISS-float now/original ~ 1.0
while the other methods stay near their current ratios.
"""
import os
import sys
import json
import time
import subprocess

T1F_SCRIPT = next((p for p in ("analyses/tier1f_hardware.py", "tier1f_hardware.py")
                   if os.path.exists(p)), "tier1f_hardware.py")
T1F_HARNESS = "multiseed_numba_turbo.py,priorwork_baselines.py"
T1F_CELLS = [("Qwen3-0.6B", "20Newsgroups"), ("Qwen3-0.6B", "ArxivClusteringS2S"),
             ("Qwen3-0.6B", "StackExchangeClustering"),
             ("Qwen3-0.6B", "RedditClusteringP2P")]

_AVX2 = {"T1F_FAISS_SIMD": "AVX2", "FAISS_OPT_LEVEL": "avx2", "OPENBLAS_CORETYPE": "Haswell",
         "MKL_ENABLE_INSTRUCTIONS": "AVX2", "NUMBA_CPU_NAME": "haswell"}
_T8 = {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8",
       "MKL_NUM_THREADS": "8", "NUMBA_NUM_THREADS": "8"}
T1F_CONFIGS = {
    "current":          {},
    "blas_prescott":    {"OPENBLAS_CORETYPE": "Prescott"},   # generic fallback kernels
    "faiss_avx2":       {"T1F_FAISS_SIMD": "AVX2", "FAISS_OPT_LEVEL": "avx2"},
    "blas_haswell":     {"OPENBLAS_CORETYPE": "Haswell",
                         "MKL_ENABLE_INSTRUCTIONS": "AVX2"},
    "all_avx2":         dict(_AVX2),
    "threads8":         dict(_T8),
    "all_avx2_threads8": {**_AVX2, **_T8},
}


# ------------------------------------------------------------------ worker
def _worker(cells, repeats, harness):
    import numpy as np
    g = globals()
    old = g["__name__"]
    g["__name__"] = "harness"
    for f in [x for x in harness.split(",") if x]:
        if os.path.exists(f):
            exec(open(f).read(), g)
    g["__name__"] = old
    import faiss
    import numba
    want = os.environ.get("T1F_FAISS_SIMD")
    if want and hasattr(faiss, "SIMDConfig"):
        try:
            faiss.SIMDConfig.set_level(faiss.to_simd_level(want))
        except Exception as e:
            print("INFO_ERR set_level failed: " + str(e), flush=True)
    simd = (faiss.SIMDConfig.get_level_name()
            if hasattr(faiss, "SIMDConfig") else "static build")
    cpu = "?"
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
               if l.startswith("model name")][0]
    except Exception:
        pass
    info = dict(cpu=cpu, faiss=faiss.__version__, faiss_simd=simd,
                faiss_opts=faiss.get_compile_options(),
                faiss_threads=faiss.omp_get_max_threads(),
                numba_threads=numba.get_num_threads(),
                numba_cpu=os.environ.get("NUMBA_CPU_NAME", "host"),
                openblas_coretype=os.environ.get("OPENBLAS_CORETYPE", "auto"))
    try:
        from threadpoolctl import threadpool_info
        info["blas"] = [(os.path.basename(str(d.get("filepath"))),
                         d.get("internal_api"), d.get("num_threads"),
                         d.get("architecture")) for d in threadpool_info()]
    except Exception:
        info["blas"] = "threadpoolctl unavailable"
    print("INFO " + json.dumps(info), flush=True)
    warmup()
    s = int(SEEDS[0])
    for (mo, ds) in cells:
        d = load_dataset(ds)
        K, N = d["n_classes"], len(d["docs"])
        emb = load_embeddings(mo, ds, N).astype(np.float32)
        bits = ((emb - emb.mean(axis=0, keepdims=True)) > 0).astype(np.uint8)
        packed = np.ascontiguousarray(np.packbits(bits, axis=1))
        pw = packed.view(np.uint64)
        D = emb.shape[1]
        meth = {
            "Float": lambda: float_kmeans(emb, K, s),
            "FAISS-float": lambda: faiss_float_kmeans(emb, K, s),
            "Bit-maj": lambda: bitmaj_turbo(packed, pw, bits, K, s),
            "FAISS-binary": lambda: faiss_binary_bitmaj(packed, bits, K, D, s),
            "Rescore(0.25)": lambda: boundary_rescore(
                emb, *floatmean_turbo(packed, pw, bits, K, D, s, 16), 0.25, K),
        }
        for name, fn in meth.items():
            fn()
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            print("ROW " + json.dumps(dict(model=mo, dataset=ds, method=name,
                                           median_s=float(np.median(ts)))),
                  flush=True)


# ------------------------------------------------------------------ driver
def run_hardware_sim(configs=None, cells=None, repeats=3, harness=T1F_HARNESS,
                     timeout=3600):
    import pandas as pd
    configs = configs or T1F_CONFIGS
    cells = cells or T1F_CELLS
    rows, infos = [], {}
    for name, env_add in configs.items():
        env = dict(os.environ)
        env.update(env_add)
        cmd = [sys.executable, T1F_SCRIPT, "--worker", "--repeats", str(repeats),
               "--harness", harness, "--cells",
               ";".join(f"{m}|{d}" for m, d in cells)]
        t0 = time.perf_counter()
        print(f"[{name}] {env_add or '(no overrides)'} ...", flush=True)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True,
                           timeout=timeout)
        if r.returncode != 0:
            print("   !! failed:", r.stderr[-1200:])
            continue
        for line in r.stdout.splitlines():
            if line.startswith("INFO "):
                infos[name] = json.loads(line[5:])
            elif line.startswith("ROW "):
                rows.append(dict(config=name, **json.loads(line[4:])))
        print(f"   done in {time.perf_counter() - t0:.0f}s | "
              f"faiss opts: {infos.get(name, {}).get('faiss_opts', '?')[:60]}")
    df = pd.DataFrame(rows)
    df.to_csv("t1f_hardware.csv", index=False)
    if df.empty:
        print("!! no configuration produced timings; see the errors above")
        return df

    out = ["TIER-1f: SIMULATED OLDER-CPU CONFIGURATIONS (median time per cell)"]
    W = df.pivot_table(index=["config", "model", "dataset"], columns="method",
                       values="median_s")
    old = None
    if os.path.exists("t0_timing.csv"):
        O = pd.read_csv("t0_timing.csv").set_index(["model", "dataset"])
        old = {"Float": "float_t_mean", "FAISS-float": "faissfloat_t_mean",
               "Bit-maj": "bitmaj_t_mean", "FAISS-binary": "faissbin_t_mean",
               "Rescore(0.25)": "rescore_t_mean"}
    for name in configs:
        if name not in W.index.get_level_values(0):
            continue
        w = W.loc[name]
        line = f"  {name:18}"
        if old is not None:
            for m, col in old.items():
                if m in w and col in O:
                    ratio = (w[m] / O.loc[w.index, col]).median()
                    line += f" {m} {ratio:4.2f}x |"
        rs = (w["FAISS-float"] / w["Rescore(0.25)"]).median()
        bm = (w["FAISS-float"] / w["Bit-maj"]).median()
        line += f"| rescore vs FAISS-float {rs:4.2f}x, bit-maj vs FAISS-float {bm:4.2f}x"
        out.append(line)
    out.append("  (ratios = now / original July timing; ~1.0 = reproduces original;"
               " rescore vs FAISS-float > 1 means rescoring is faster)")
    out.append("  original July ratio, rescore vs FAISS-float: see t0_timing.csv "
               "(paper environment)")
    for name, inf in infos.items():
        out.append(f"  [{name}] cpu='{inf.get('cpu')}' faiss {inf.get('faiss')} simd={inf.get('faiss_simd')}"
                   f" faiss_threads={inf.get('faiss_threads')} numba={inf.get('numba_threads')}"
                   f" blas={inf.get('blas')}")
    txt = "\n".join(out)
    print("\n" + txt)
    open("t1f_digest.txt", "w").write(txt)
    return df


if __name__ == "__main__" and "--worker" in sys.argv:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--harness", default=T1F_HARNESS)
    ap.add_argument("--cells", required=True)
    a = ap.parse_args()
    cells = [tuple(c.split("|")) for c in a.cells.split(";")]
    _worker(cells, a.repeats, a.harness)
