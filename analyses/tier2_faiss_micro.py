"""
tier2_faiss_micro.py
====================
Where does the bit-majority vs FAISS-binary gap come from? Both share the same
init, incremental updates and majority vote (and produce identical partitions),
so the only per-iteration difference is the ASSIGNMENT step:

    ours   : assign_pc64(pw, cw)                       (fused SWAR popcount argmin)
    FAISS  : index.reset(); index.add(cb)              (rebuild, as in the paper)
             or in-place copy into index.xb            (build once, update codes)
             then index.search(packed, 1)

Each component is timed separately (min over repeats, after warmup) on the same
packed points and the same k binary centroids, at the real-cell shapes and at
1M points. Thread counts are matched (FAISS OpenMP threads = Numba threads).

    load_harness()                         # as for Tier 1 (both files, guarded)
    exec(open('tier2_faiss_micro.py').read())
    run_faiss_micro()                      # -> t2_faiss_micro.csv, t2_faiss_digest.txt
"""
import time
import numpy as np
import pandas as pd

MICRO_GRID = [  # (N, D, k): real-cell shapes, then the 1M synthetic regime
    (11314, 384, 20), (11314, 1024, 20), (7452, 1024, 12),
    (9995, 768, 87), (9995, 1024, 87),
    (1_000_000, 1024, 20), (1_000_000, 1024, 100), (1_000_000, 1024, 500),
]
MICRO_REPEATS = 7


def _tmin(fn, reps):
    fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def run_faiss_micro(grid=MICRO_GRID, reps=MICRO_REPEATS, seed=0):
    import faiss
    import numba
    nthr = numba.get_num_threads()
    faiss.omp_set_num_threads(nthr)
    warmup()
    rng = np.random.default_rng(seed)
    rows = []
    for (N, D, k) in grid:
        packed = np.ascontiguousarray(
            np.packbits(rng.integers(0, 2, (N, D), dtype=np.uint8), axis=1))
        pw = packed.view(np.uint64)
        cb = np.ascontiguousarray(packed[rng.choice(N, k, replace=False)])
        cw = cb.view(np.uint64)
        r = max(2, reps if N <= 100_000 else 3)

        t_ours = _tmin(lambda: assign_pc64(pw, cw), r)

        index = faiss.IndexBinaryFlat(D)
        index.add(cb)

        def rebuild():
            index.reset()
            index.add(cb)
        t_rebuild = _tmin(rebuild, r)

        def inplace():                       # build once, overwrite codes
            faiss.copy_array_to_vector(cb.ravel(), index.xb)
        t_inplace = _tmin(inplace, r)

        t_search = _tmin(lambda: index.search(packed, 1), r)

        a_ours, _ = assign_pc64(pw, cw)
        _, lbl = index.search(packed, 1)
        agree = float(np.mean(a_ours == lbl.ravel()))

        rows.append(dict(N=N, D=D, k=k, threads=nthr,
                         ours_assign_s=t_ours, faiss_rebuild_s=t_rebuild,
                         faiss_inplace_s=t_inplace, faiss_search_s=t_search,
                         faiss_iter_rebuild_s=t_rebuild + t_search,
                         faiss_iter_inplace_s=t_inplace + t_search,
                         search_over_ours=t_search / t_ours,
                         rebuild_share_of_faiss_iter=t_rebuild / (t_rebuild + t_search),
                         assign_agreement=agree))
        print(f"N={N:>9,} D={D:4} k={k:3}  ours {1e3*t_ours:9.2f} ms | FAISS "
              f"search {1e3*t_search:9.2f} ms  rebuild {1e3*t_rebuild:7.3f} ms  "
              f"in-place {1e3*t_inplace:7.3f} ms | search/ours "
              f"{t_search/t_ours:5.2f}x | agree {agree:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv("t2_faiss_micro.csv", index=False)
    lines = [f"FAISS assignment microbenchmark (threads={nthr}, min of repeats)",
             f"  FAISS search / our assign_pc64: median "
             f"{df.search_over_ours.median():.2f}x "
             f"[{df.search_over_ours.min():.2f}-{df.search_over_ours.max():.2f}]",
             f"  index rebuild (reset+add) share of a FAISS iteration: median "
             f"{100*df.rebuild_share_of_faiss_iter.median():.2f}% "
             f"(max {100*df.rebuild_share_of_faiss_iter.max():.2f}%)",
             f"  build-once in-place update vs rebuild: median "
             f"{(df.faiss_inplace_s/df.faiss_rebuild_s).median():.2f}x the cost",
             f"  assignment agreement ours vs FAISS: min "
             f"{df.assign_agreement.min():.4f} (ties may break differently)"]
    txt = "\n".join(lines)
    print("\n" + txt)
    open("t2_faiss_digest.txt", "w").write(txt)
    return df
