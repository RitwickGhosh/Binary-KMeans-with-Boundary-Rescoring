# Binary K-Means with Boundary Rescoring

Code for the paper

> **Binarizing Text Embeddings for K-Means Clustering: Boundary Rescoring and the Speed–Quality–Storage Trade-off**
> Ritwick Ghosh (NDTV).
> *Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)*, August 1–5, 2027, San Jose, CA, USA.
> DOI: [10.1145/3862868.3871144](https://doi.org/10.1145/3862868.3871144)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25455510.svg)](https://doi.org/10.5281/zenodo.25455510)

Archived code (v1.0.0, the version used for the camera-ready paper):
[10.5281/zenodo.25455510](https://doi.org/10.5281/zenodo.25455510)

This repository contains everything needed to regenerate the paper's tables and figures:
the Numba `popcount` kernels, our clustering variants, the prior-work baselines, the
synthetic scaling study, the int8 comparison, and the scripts behind the appendix
analyses. **No result files are included**; every number is produced by the scripts below.

---

## What the paper shows

Binary embeddings (sign-thresholding float embeddings at zero) reduce storage by 32× and
are standard in retrieval. We ask whether that compression is practical for **K-Means
clustering** of text embeddings and map the trade-off among speed, quality and storage.

1. **Boundary rescoring.** Naive bit-majority K-Means loses up to ~14% NMI (worst case;
   typically 1–4% on newer models). After clustering binary points against
   continuous-mean centroids, we re-assign only the lowest-margin `ρ·N` points in float.
   With `ρ = 0.25`, rescoring is equivalent to float K-Means within ±0.01 NMI (paired
   TOST, 32 seeds) on 15 of 20 (model, dataset) configurations; the other five lose
   0.0075–0.013 NMI. Selecting by margin, not at random, is what makes it work.
2. **Popcount kernels.** Our Numba-compiled 1-bit assignment and update kernels are
   10–30× faster than a BLAS float Lloyd baseline, and 3–7× faster than the same K-Means
   loop driven by FAISS `IndexBinaryFlat` (identical partitions). The gain comes from the
   assignment call, i.e. from implementation rather than algorithm.
3. **Costs, stated plainly.** Rescoring keeps a higher-precision copy of the points
   during clustering, so it is not a 32×-compressed method *while clustering*; a
   `popcount` shortlist bounds its per-iteration cost at ≤0.0002 NMI. int8 is
   near-lossless for clustering, and rescoring against int8 streamed from disk needs
   0.19 GiB peak RAM at 1M × 1024 (synthetic), vs. 3.85 GiB for float K-Means.

---

## Repository layout

```
Binary-KMeans-with-Boundary-Rescoring/
├── README.md
├── LICENSE                 MIT
├── CITATION.cff            citation metadata (GitHub "Cite this repository")
├── .zenodo.json            archive metadata for Zenodo
├── CHANGELOG.md
├── requirements.txt
├── reproduce.py            one-command driver for the main experiments
├── prepare_data.py         stage 0: download datasets, compute and cache embeddings
├── priorwork_baselines.py  core module: kernels, our methods, prior-work baselines,
│                           and the benchmark harness (run_all_v2)
├── scaling_benchmark.py    synthetic scaling study to 1M points
├── int8_compare.py         int8 clustering and int8 rescoring
└── analyses/               scripts behind the equivalence tests, ablations,
                            memory measurement and appendix (see analyses/README.md)
```

Generated caches (`dataset_cache/`, `emb_cache/`) and all result files are git-ignored.

---

## Installation

Python 3.10+ (tested with 3.12 on Linux).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

- A CUDA GPU is recommended for stage 0 (embedding inference). All clustering runs on CPU.
- `faiss-cpu` and `pqkmeans` are optional. Without them the corresponding baselines are
  skipped and this is logged. `pqkmeans` builds a C++ extension and may need a compiler
  (and possibly `numpy<2` in a separate environment).
- `google/embeddinggemma-300m` is gated on Hugging Face. Accept its terms, then
  `export HF_TOKEN=...` before stage 0. Never hard-code the token. Without it, the other
  four models still run.

---

## Reproducing the paper

### Stage 0: datasets and embeddings (once; GPU recommended)

```bash
python prepare_data.py
```

Builds four corpora (20 Newsgroups via scikit-learn; ArxivClusteringS2S,
StackExchangeClustering and RedditClusteringP2P from MTEB, each stratified-subsampled to
≤10,000 documents) and caches embeddings from five models: MiniLM-L6-v2,
EmbeddingGemma-300m, Qwen3-Embedding-0.6B, BGE-M3 and mxbai-embed-large-v1. Both caches
are resumable.

### Stages 1–4: main experiments (CPU)

```bash
python reproduce.py --stage all                       # everything
python reproduce.py --stage all --final-pass single   # exactly as reported in the paper
```

or one stage at a time:

```bash
python reproduce.py --stage baselines            # quality + speed, all methods, exact float-mean
python reproduce.py --stage baselines-shortlist  # same with the popcount shortlist (T = 16)
python reproduce.py --stage scaling              # synthetic scaling to 1M points
python reproduce.py --stage int8                 # int8 clustering and int8 rescoring
```

In a notebook:

```python
exec(open("priorwork_baselines.py").read())   # loads kernels, methods, baselines (runs nothing)
run_all_v2(cells="all", shortlist_T=16)
```

### Where each result comes from

| Paper item | Script | Entry point |
|---|---|---|
| Table 4 (quality), Table 5 (speed), Table 6 (ρ sweep), Fig. 1 | `priorwork_baselines.py` | `run_all_v2(cells="all", shortlist_T=16)` → `baselines_per_seed.csv` |
| §5.5 shortlist check | `priorwork_baselines.py` | `run_all_v2` with and without `shortlist_T=16` |
| Table 3 (int8) | `int8_compare.py` | `run_int8`, `run_int8_rescore`, `run_int8_rescore_scaling` |
| Table 7, Fig. 2 (scaling to 1M) | `scaling_benchmark.py` | `run_scaling()` |
| Table 1 (peak memory) | `analyses/tier1_memory.py` | `run_memory(N=1_000_000, D=1024, ks=(100,), iters=10)` |
| TOST equivalence (32 seeds), Table 8, Appendix B–C | `analyses/tier1_ablation.py` | `run_tier1(cells="all"); summarize_tier1()` |
| Table 9 (per-cell NMI ± std, ARI, time) | `analyses/make_percell_table.py` | `python analyses/make_percell_table.py baselines_per_seed.csv` |
| Held-out ρ choice, per-cell timing statistics | `analyses/tier0_stats.py` | `python analyses/tier0_stats.py` |
| Stopping rule; FAISS float vs. binary assignment | `analyses/tier1c_extra.py` | `run_stoprule()`, `run_flat_vs_binary()` |
| k = K/2 and 2K; Reddit class-size analysis | `analyses/tier1b_k_reddit.py` | `run_tier1b(); summarize_tier1b()` |
| Reddit diagnostics (document length, warm start) | `analyses/tier1d_reddit_mechanism.py` | `run_reddit_mechanism()` |
| Hubness diagnostic | `analyses/hubness_diagnostic.py` | `run_hubness()` |
| Final-pass convergence; fixed-seed timing | `analyses/tier1e_followup.py` | `trace_nonconverged(); fixed_seed_timing()` |
| Appendix D (FAISS assignment microbenchmark) | `analyses/tier2_faiss_micro.py` | `run_faiss_micro()` |
| FAISS-float timing under BLAS/SIMD/thread settings | `analyses/tier1f_hardware.py` | `run_hardware_sim()` |

Run everything from the repository root. Outputs are written there as CSV/TXT files.

---

## Methodology notes

- **Protocol.** k-means++ initialization, `N_INIT = 5` restarts, `MAX_ITER = 50`, k equal
  to the number of classes. Eight seeds drawn from `np.random.default_rng(42)`; the
  equivalence test adds 24 seeds from meta-seed 2027 (32 in total). Each variant is
  paired with the float run of the same seed.
- **Equivalence.** Paired two one-sided tests with a margin of Δ = 0.01 NMI, fixed before
  testing. A configuration is equivalent if the 90% paired CI lies within ±Δ.
- **Kernels.** SWAR `popcount` on 64-bit words for assignment and seeding; incremental
  centroid updates over reassigned points only. The `popcount` shortlist is the only
  approximate path, and the final assignment and rescoring margins are always exact.
- **Final pass.** `FINAL_PASS = "converge"` (default) repeats the exact float-mean pass
  until no point changes. `FINAL_PASS = "single"` (or `--final-pass single`) is the
  single exact pass used for the paper's tables; the median NMI difference is < 0.0001.
- **Initializer.** `binary_kmeanspp` weights points by squared Hamming distance, which is
  greedier than standard k-means++. It is kept as used in the paper; standard weighting
  changes rescoring NMI by a median of +0.0009 (no significant configuration).
- **Storage matching.** All binary and quantized baselines use `D` bits per vector.
- **Timing.** Real-data times are the mean of one timed run per seed over 8 seeds, after
  Numba warm-up. The synthetic scaling study uses a fixed 10 iterations, one restart, and
  the minimum over trials.
- **Machine dependence.** Speedups depend on the CPU, BLAS build, core count and
  `POPCNT` support. Comparisons against FAISS-float depend in particular on the machine
  (CPU generation and instruction-set support) and on the implementation (library
  version, BLAS build and optimizations); ratios measured elsewhere may differ
  substantially, even reverse.

---

## Citation

```bibtex
@inproceedings{ghosh2027binarizing,
  author    = {Ghosh, Ritwick},
  title     = {Binarizing Text Embeddings for K-Means Clustering: Boundary Rescoring
               and the Speed--Quality--Storage Trade-off},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery
               and Data Mining V.1 (KDD '27)},
  year      = {2027},
  month     = aug,
  address   = {San Jose, CA, USA},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3862868.3871144}
}
```

To cite the code itself:

```bibtex
@software{ghosh2026binarykmeans,
  author    = {Ghosh, Ritwick},
  title     = {Binary K-Means with Boundary Rescoring (code for "Binarizing Text
               Embeddings for K-Means Clustering", KDD '27)},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25455510},
  url       = {https://doi.org/10.5281/zenodo.25455510}
}
```

## License

MIT (see `LICENSE`). Datasets and models are downloaded from their original sources under
their own licenses and are not redistributed here.
