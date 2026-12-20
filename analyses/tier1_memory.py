"""
tier1_memory.py
===============
Measured peak working memory (RAM) at 1M points for a MEMORY-LEAN
implementation of the SAME algorithms, vs. the as-submitted research code.

Same algorithm, less memory:
  * delta_update / sums / majority vote read the PACKED bits directly
    (the submitted code keeps an unpacked N x D uint8 copy for this);
  * boundary rescoring makes two chunked passes over the retained
    representation (centroid sums, then the rescored rows), so int8 codes can
    stay in RAM as int8 -- or be streamed from disk -- instead of being
    dequantized into a full float32 matrix.
A built-in VERIFY step checks the lean code reproduces the reference outputs.

Each method runs in its OWN Python process. After imports and Numba warmup the
worker resets the kernel's peak-RSS counter (/proc/self/clear_refs = 5), records
current RSS, loads ONLY the data that method needs, runs it, and reports
net peak = VmHWM - RSS-before. Interpreter/library overhead is therefore
excluded; everything the method allocates (data, centroids, LUTs, sums,
assignments, temporaries) is included.

Usage (notebook, from the folder with priorwork_baselines.py and this file):

    exec(open('tier1_memory.py').read())
    run_memory(N=1_000_000, D=1024, ks=(100,), iters=10)   # ~10-20 min
    # quick smoke test first:
    run_memory(N=50_000, D=1024, ks=(100,), iters=3, data_dir="mem_small")

Outputs: t1_memory_measured.csv, t1_memory_verify.json, t1_memory_digest.txt
"""
import os
import sys
import json
import time
import subprocess
import numpy as np
from numba import njit

MEM_SCRIPT = next((p for p in ("analyses/tier1_memory.py", "tier1_memory.py")
                   if os.path.exists(p)), "tier1_memory.py")
MEM_HARNESS = "multiseed_numba_turbo.py,priorwork_baselines.py"  # loaded in order; missing files skipped
CHUNK = 2048

METHODS = [
    "float_submitted",          # scaling-benchmark float Lloyd (N x k temps)
    "float_lean",               # chunked float Lloyd
    "harness_submitted",        # run_all_v2 state: float + centered float
                                # + unpacked bits + packed, then bit-maj
    "bitmaj_lean",              # packed bits only
    "floatmean_lean",           # packed bits + LUTs (shortlist T=16)
    "rescore_float_lean",       # float-mean + float32 matrix in RAM
    "rescore_int8_dequant",     # float-mean + int8 dequantized to float32
                                # (as in int8_compare.py)
    "rescore_int8_ram_lean",    # float-mean + int8 codes in RAM, chunked
    "rescore_int8_stream_lean", # float-mean + int8 codes streamed from disk
]


# ===========================================================================
# Lean kernels: operate on PACKED bits (np.packbits big-endian bit order)
# ===========================================================================
@njit()
def build_sums_packed(packed, a, k, D):
    N, B = packed.shape
    S = np.zeros((k, D), np.int64)
    cnt = np.zeros(k, np.int64)
    for i in range(N):
        c = a[i]
        cnt[c] += 1
        for b in range(B):
            v = packed[i, b]
            if v:
                for t in range(8):
                    if (v >> (7 - t)) & 1:
                        S[c, 8 * b + t] += 1
    return S, cnt


@njit()
def delta_update_packed(packed, a_old, a_new, S, cnt):
    N, B = packed.shape
    nch = 0
    for i in range(N):
        o = a_old[i]
        n = a_new[i]
        if o != n:
            nch += 1
            cnt[o] -= 1
            cnt[n] += 1
            for b in range(B):
                v = packed[i, b]
                if v:
                    for t in range(8):
                        if (v >> (7 - t)) & 1:
                            d = 8 * b + t
                            S[o, d] -= 1
                            S[n, d] += 1
    return nch


@njit()
def majority_pack_packed(S, cnt, packed, rnd_idx):
    k, D = S.shape
    B = D // 8
    cb = np.zeros((k, B), np.uint8)
    for c in range(k):
        if cnt[c] == 0:
            for b in range(B):
                cb[c, b] = packed[rnd_idx[c], b]
        else:
            for b in range(B):
                v = 0
                for t in range(8):
                    if 2 * S[c, 8 * b + t] >= cnt[c]:
                        v |= (1 << (7 - t))
                cb[c, b] = v
    return cb


def warm_lean():
    rng = np.random.default_rng(0)
    b = rng.integers(0, 2, (64, 64)).astype(np.uint8)
    p = np.ascontiguousarray(np.packbits(b, axis=1))
    a = (np.arange(64) % 3).astype(np.int64)
    S, cnt = build_sums_packed(p, a, 3, 64)
    _ = delta_update_packed(p, a, (a + 1) % 3, S, cnt)
    _ = majority_pack_packed(S, cnt, p, np.zeros(3, np.int64))


# ===========================================================================
# Algorithms (fixed iterations, single init -- same protocol as the scaling
# study). *_ref = submitted-style memory layout, *_lean = lean layout.
# ===========================================================================
def bitmaj_ref(packed, pw, bits, k, iters, seed):
    rng = np.random.default_rng(seed)
    N = bits.shape[0]
    idx = rng.choice(N, k, replace=False)
    a, _ = assign_pc64(pw, np.ascontiguousarray(packed[idx]).view(np.uint64))
    S, cnt = build_sums(bits, a, k)
    for _ in range(iters):
        rnd_idx = rng.integers(0, N, k)
        cb = majority_pack(S, cnt, bits, rnd_idx)
        a_new, _ = assign_pc64(pw, np.ascontiguousarray(cb).view(np.uint64))
        delta_update(bits, a, a_new, S, cnt)
        a = a_new
    return a


def bitmaj_lean(packed, pw, k, D, iters, seed):
    rng = np.random.default_rng(seed)
    N = packed.shape[0]
    idx = rng.choice(N, k, replace=False)
    a, _ = assign_pc64(pw, np.ascontiguousarray(packed[idx]).view(np.uint64))
    S, cnt = build_sums_packed(packed, a, k, D)
    for _ in range(iters):
        rnd_idx = rng.integers(0, N, k)
        cb = majority_pack_packed(S, cnt, packed, rnd_idx)
        a_new, _ = assign_pc64(pw, np.ascontiguousarray(cb).view(np.uint64))
        delta_update_packed(packed, a, a_new, S, cnt)
        a = a_new
    return a


def _fm_core(packed, pw, k, D, iters, seed, T, sums_fn, delta_fn):
    rng = np.random.default_rng(seed)
    N = packed.shape[0]
    B = D // 8
    use_sl = T is not None and T < k
    idx = rng.choice(N, k, replace=False)
    a, _ = assign_pc64(pw, np.ascontiguousarray(packed[idx]).view(np.uint64))
    S, cnt = sums_fn(a)
    for _ in range(iters):
        C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
        luts = build_luts(C, B)
        c_sq = (C * C).sum(axis=1).astype(np.float32)
        if use_sl:
            cb = np.ascontiguousarray(np.packbits((C > 0).astype(np.uint8),
                                                  axis=1))
            a_new, _, _ = lut_shortlist(packed, pw, cb.view(np.uint64), luts,
                                        c_sq, np.float32(D), T)
        else:
            a_new, _, _ = lut_full(packed, luts, c_sq, np.float32(D))
        delta_fn(a, a_new, S, cnt)
        a = a_new
    C = (2.0 * S / np.maximum(cnt, 1)[:, None] - 1.0).astype(np.float32)
    luts = build_luts(C, B)
    c_sq = (C * C).sum(axis=1).astype(np.float32)
    a_fin, _, marg = lut_full(packed, luts, c_sq, np.float32(D))
    return a_fin, marg


def floatmean_ref(packed, pw, bits, k, D, iters, seed, T=16):
    return _fm_core(packed, pw, k, D, iters, seed, T,
                    lambda a: build_sums(bits, a, k),
                    lambda a, an, S, c: delta_update(bits, a, an, S, c))


def floatmean_lean(packed, pw, k, D, iters, seed, T=16):
    return _fm_core(packed, pw, k, D, iters, seed, T,
                    lambda a: build_sums_packed(packed, a, k, D),
                    lambda a, an, S, c: delta_update_packed(packed, a, an, S, c))


def float_ref(X, k, iters, seed):
    """Scaling-benchmark float Lloyd (full N x k distance temporaries)."""
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    x_sq = (X * X).sum(axis=1)
    C = X[rng.choice(N, k, replace=False)].copy()
    for _ in range(iters):
        c_sq = (C * C).sum(axis=1)
        a = (x_sq[:, None] + c_sq[None, :] - 2.0 * X @ C.T).argmin(axis=1)
        for c in range(k):
            m = X[a == c]
            if len(m):
                C[c] = m.mean(axis=0)
    return a


def _accumulate(sums, ac, Xc):
    order = np.argsort(ac, kind="stable")
    acs = ac[order]
    starts = np.r_[0, np.flatnonzero(np.diff(acs)) + 1]
    sums[acs[starts]] += np.add.reduceat(Xc[order], starts, axis=0,
                                         dtype=np.float64)


def float_lean(X, k, iters, seed, chunk=CHUNK):
    """Chunked float Lloyd: no N x k temporaries, no per-cluster copies."""
    rng = np.random.default_rng(seed)
    N, D = X.shape
    C = X[rng.choice(N, k, replace=False)].copy()
    a = np.empty(N, np.int64)
    for _ in range(iters):
        c_sq = (C * C).sum(axis=1)
        sums = np.zeros((k, D), np.float64)
        for s in range(0, N, chunk):
            Xc = X[s:s + chunk]
            ac = (c_sq[None, :] - 2.0 * Xc @ C.T).argmin(axis=1)
            a[s:s + chunk] = ac
            _accumulate(sums, ac, Xc)
        cnt = np.bincount(a, minlength=k)
        nz = cnt > 0
        C[nz] = (sums[nz] / cnt[nz, None]).astype(np.float32)
    return a


# --------------------------- rescoring sources -----------------------------
class SrcF32:
    def __init__(self, X):
        self.X = X
        self.N, self.D = X.shape

    def chunks(self, chunk):
        for s in range(0, self.N, chunk):
            yield s, self.X[s:s + chunk]


class SrcInt8RAM:
    def __init__(self, codes, scale):
        self.codes, self.scale = codes, scale
        self.N, self.D = codes.shape

    def chunks(self, chunk):
        for s in range(0, self.N, chunk):
            x = self.codes[s:s + chunk].astype(np.float32)
            x *= self.scale
            yield s, x


class SrcInt8Stream:
    def __init__(self, path, scale, N, D):
        self.path, self.scale, self.N, self.D = path, scale, N, D

    def chunks(self, chunk):
        with open(self.path, "rb") as f:
            for s in range(0, self.N, chunk):
                n = min(chunk, self.N - s)
                f.seek(s * self.D)
                buf = np.fromfile(f, dtype=np.int8, count=n * self.D)
                x = buf.reshape(n, self.D).astype(np.float32)
                del buf
                x *= self.scale
                yield s, x


def rescore_lean(src, assign, margins, rho, k, chunk=CHUNK):
    """Boundary rescoring in two chunked passes over `src` (same rule as the
    submitted boundary_rescore: lowest-margin rho*N points, float centroids
    = per-cluster means of the retained representation)."""
    N, D = src.N, src.D
    n_res = int(rho * N)
    idx = np.argpartition(margins, n_res - 1)[:n_res]
    res = np.zeros(N, dtype=bool)
    res[idx] = True
    sums = np.zeros((k, D), np.float64)
    for s, Xc in src.chunks(chunk):                       # pass 1: centroids
        _accumulate(sums, assign[s:s + len(Xc)], Xc)
    cnt = np.bincount(assign, minlength=k)
    Cf = np.zeros((k, D), np.float32)
    nz = cnt > 0
    Cf[nz] = (sums[nz] / cnt[nz, None]).astype(np.float32)
    c_sq = (Cf * Cf).sum(axis=1)
    out = assign.copy()
    for s, Xc in src.chunks(chunk):                       # pass 2: reassign
        m = res[s:s + len(Xc)]
        if m.any():
            sl = out[s:s + len(Xc)]
            sl[m] = (c_sq[None, :] - 2.0 * Xc[m] @ Cf.T).argmin(axis=1)
    return out


# ===========================================================================
# Data generation (driver side; numpy only)
# ===========================================================================
def gen_data(N, D, data_dir, kmax=500, seed=42, chunk=100_000):
    meta_p = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        if meta.get("N") == N and meta.get("D") == D:
            print(f"data in {data_dir} already present (N={N}, D={D})")
            return
    os.makedirs(data_dir, exist_ok=True)
    print(f"generating synthetic data N={N:,} D={D} -> {data_dir} ...")
    rng = np.random.default_rng(seed)
    n_blobs = min(kmax * 2, 200)
    centers = rng.normal(scale=1.0, size=(n_blobs, D)).astype(np.float32)
    X = np.empty((N, D), np.float32)
    for s in range(0, N, chunk):
        n = min(chunk, N - s)
        Xc = centers[rng.integers(0, n_blobs, n)] \
            + rng.normal(scale=1.5, size=(n, D)).astype(np.float32)
        Xc /= (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)
        X[s:s + n] = Xc
    np.save(os.path.join(data_dir, "emb.npy"), X)
    mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
    packed = np.empty((N, D // 8), np.uint8)
    for s in range(0, N, chunk):
        packed[s:s + chunk] = np.packbits((X[s:s + chunk] - mean) > 0, axis=1)
    np.save(os.path.join(data_dir, "packed.npy"), packed)
    np.save(os.path.join(data_dir, "mean.npy"), mean)
    scale = (np.abs(X).max(axis=0) / 127.0).astype(np.float32)
    scale[scale == 0] = 1.0
    np.save(os.path.join(data_dir, "int8_scale.npy"), scale)
    with open(os.path.join(data_dir, "int8.bin"), "wb") as f:
        for s in range(0, N, chunk):
            q = np.clip(np.round(X[s:s + chunk] / scale), -127, 127)
            f.write(q.astype(np.int8).tobytes())
    json.dump(dict(N=N, D=D), open(meta_p, "w"))
    del X, packed
    print("  files:", {fn: f"{os.path.getsize(os.path.join(data_dir, fn))/1e6:.1f} MB"
                      for fn in ["emb.npy", "packed.npy", "int8.bin"]})


# ===========================================================================
# Worker (runs in its own process)
# ===========================================================================
def _status_kb(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1])
    return -1


def _reset_peak():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except Exception:
        return False


def _load(data_dir, what):
    p = lambda fn: os.path.join(data_dir, fn)
    meta = json.load(open(p("meta.json")))
    N, D = meta["N"], meta["D"]
    if what == "float":
        return np.load(p("emb.npy"))
    if what == "packed":
        packed = np.load(p("packed.npy"))
        return packed, packed.view(np.uint64)
    if what == "int8_ram":
        codes = np.fromfile(p("int8.bin"), dtype=np.int8).reshape(N, D)
        return codes, np.load(p("int8_scale.npy"))
    if what == "int8_stream":
        return p("int8.bin"), np.load(p("int8_scale.npy")), N, D
    raise ValueError(what)


def run_method(method, data_dir, k, iters, seed, T=16, rho=0.25):
    meta = json.load(open(os.path.join(data_dir, "meta.json")))
    N, D = meta["N"], meta["D"]
    if method == "float_submitted":
        float_ref(_load(data_dir, "float"), k, iters, seed)
    elif method == "float_lean":
        float_lean(_load(data_dir, "float"), k, iters, seed)
    elif method == "harness_submitted":
        emb = _load(data_dir, "float")
        emb_c = emb - emb.mean(axis=0, keepdims=True)
        bits = (emb_c > 0).astype(np.uint8)
        packed = np.ascontiguousarray(np.packbits(bits, axis=1))
        bitmaj_ref(packed, packed.view(np.uint64), bits, k, iters, seed)
    elif method == "bitmaj_lean":
        packed, pw = _load(data_dir, "packed")
        bitmaj_lean(packed, pw, k, D, iters, seed)
    else:
        packed, pw = _load(data_dir, "packed")
        a, m = floatmean_lean(packed, pw, k, D, iters, seed, T)
        if method == "floatmean_lean":
            pass
        elif method == "rescore_float_lean":
            rescore_lean(SrcF32(_load(data_dir, "float")), a, m, rho, k)
        elif method == "rescore_int8_dequant":
            codes, scale = _load(data_dir, "int8_ram")
            emb_q = codes.astype(np.float32) * scale
            del codes
            boundary_rescore(emb_q, a, m, rho, k)
        elif method == "rescore_int8_ram_lean":
            codes, scale = _load(data_dir, "int8_ram")
            rescore_lean(SrcInt8RAM(codes, scale), a, m, rho, k)
        elif method == "rescore_int8_stream_lean":
            rescore_lean(SrcInt8Stream(*_load(data_dir, "int8_stream")),
                         a, m, rho, k)
        else:
            raise ValueError(method)


def run_verify(data_dir, k, iters, seed, T=16, rho=0.25):
    """Lean code must reproduce the reference (submitted-layout) outputs."""
    meta = json.load(open(os.path.join(data_dir, "meta.json")))
    N, D = meta["N"], meta["D"]
    emb = _load(data_dir, "float")
    packed, pw = _load(data_dir, "packed")
    bits = np.unpackbits(packed, axis=1)
    out = {}
    out["bitmaj_identical"] = bool(np.array_equal(
        bitmaj_ref(packed, pw, bits, k, iters, seed),
        bitmaj_lean(packed, pw, k, D, iters, seed)))
    a_r, m_r = floatmean_ref(packed, pw, bits, k, D, iters, seed, T)
    a_l, m_l = floatmean_lean(packed, pw, k, D, iters, seed, T)
    out["floatmean_identical"] = bool(np.array_equal(a_r, a_l)
                                      and np.allclose(m_r, m_l))
    codes, scale = _load(data_dir, "int8_ram")
    emb_q = codes.astype(np.float32) * scale
    ref = boundary_rescore(emb_q, a_l, m_l, rho, k)
    out["rescore_int8_ram_agree"] = float(np.mean(
        ref == rescore_lean(SrcInt8RAM(codes, scale), a_l, m_l, rho, k)))
    out["rescore_int8_stream_agree"] = float(np.mean(
        ref == rescore_lean(SrcInt8Stream(*_load(data_dir, "int8_stream")),
                            a_l, m_l, rho, k)))
    out["rescore_float_agree"] = float(np.mean(
        boundary_rescore(emb, a_l, m_l, rho, k)
        == rescore_lean(SrcF32(emb), a_l, m_l, rho, k)))
    out["float_lean_agree"] = float(np.mean(
        float_ref(emb, k, iters, seed) == float_lean(emb, k, iters, seed)))
    return out


def _worker_main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--harness", default=MEM_HARNESS)
    args = ap.parse_args(argv)
    g = globals()
    old = g["__name__"]
    g["__name__"] = "harness"             # do NOT trigger the harness main
    loaded = []
    for f in [x.strip() for x in str(args.harness).split(",") if x.strip()]:
        if os.path.exists(f):
            exec(open(f).read(), g)
            loaded.append(f)
    g["__name__"] = old
    need = ["warmup", "assign_pc64", "build_sums", "delta_update",
            "majority_pack", "build_luts", "lut_full", "lut_shortlist",
            "boundary_rescore"]
    miss = [n for n in need if n not in g]
    if miss:
        raise RuntimeError(f"harness {loaded} missing {miss}")
    warmup()
    warm_lean()
    if args.worker == "verify":
        res = run_verify(args.data, args.k, args.iters, args.seed)
        print(json.dumps(dict(method="verify", **res)))
        return
    ok = _reset_peak()
    base = _status_kb("VmRSS")
    t0 = time.perf_counter()
    run_method(args.worker, args.data, args.k, args.iters, args.seed)
    dt = time.perf_counter() - t0
    peak = _status_kb("VmHWM")
    print(json.dumps(dict(method=args.worker, k=args.k, iters=args.iters,
                          base_mb=base / 1024, peak_mb=peak / 1024,
                          net_mb=(peak - base) / 1024, time_s=dt,
                          peak_reset_ok=ok)))


# ===========================================================================
# Driver (call from the notebook)
# ===========================================================================
def _launch(args, timeout):
    cmd = [sys.executable, MEM_SCRIPT] + [str(a) for a in args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode != 0 or not lines:
        print("   !! worker failed:", r.stderr[-800:])
        return None
    return json.loads(lines[-1])


def run_memory(N=1_000_000, D=1024, ks=(100,), iters=10, seed=42,
               data_dir="mem_data", methods=None, harness=MEM_HARNESS,
               verify=True, verify_N=50_000, timeout=3600):
    import pandas as pd
    if isinstance(harness, (list, tuple)):
        harness = ",".join(harness)
    methods = methods or METHODS
    if verify:
        vdir = data_dir + "_verify"
        gen_data(verify_N, D, vdir, kmax=max(ks), seed=seed)
        print("verifying lean == reference outputs ...")
        v = _launch(["--worker", "verify", "--data", vdir, "--k", max(ks),
                     "--iters", 3, "--seed", seed, "--harness", harness],
                    timeout)
        print("   ", v)
        json.dump(v, open("t1_memory_verify.json", "w"), indent=1)
    gen_data(N, D, data_dir, kmax=max(ks), seed=seed)
    rows = []
    for k in ks:
        for m in methods:
            print(f"[k={k}] {m:26} ...", end=" ", flush=True)
            r = _launch(["--worker", m, "--data", data_dir, "--k", k,
                         "--iters", iters, "--seed", seed,
                         "--harness", harness], timeout)
            if r:
                rows.append(dict(N=N, D=D, **r))
                print(f"net peak {r['net_mb']:9.1f} MB   {r['time_s']:7.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv("t1_memory_measured.csv", index=False)
    sizes = {fn: os.path.getsize(os.path.join(data_dir, fn)) / 1e6
             for fn in ["emb.npy", "packed.npy", "int8.bin"]}
    lines = [f"MEASURED NET PEAK RAM  N={N:,} D={D} iters={iters} "
             f"(per-process, after warmup; VmHWM - RSS_before)"]
    for k in ks:
        d = df[df.k == k]
        if not len(d):
            continue
        ref = d[d.method == "float_lean"].net_mb
        ref = float(ref.iloc[0]) if len(ref) else np.nan
        lines.append(f"  k={k}:")
        for _, r in d.iterrows():
            lines.append(f"    {r.method:26} {r.net_mb:9.1f} MB   "
                         f"{ref / r.net_mb:6.1f}x less than float_lean   "
                         f"{r.time_s:7.1f}s")
    lines.append("  on-disk: " + ", ".join(f"{k_} {v:.1f} MB"
                                            for k_, v in sizes.items()))
    if verify and v:
        lines.append("  verify (lean vs reference): " + json.dumps(v))
    txt = "\n".join(lines)
    print("\n" + txt)
    open("t1_memory_digest.txt", "w").write(txt)
    return df


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker_main(sys.argv[1:])
