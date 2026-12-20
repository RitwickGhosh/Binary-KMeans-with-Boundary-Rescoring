# Analyses

Scripts behind the paper's equivalence tests, ablations, memory measurement, Reddit
diagnostics and appendix. They reuse the harness in `priorwork_baselines.py` and the
caches built by `prepare_data.py`. Run everything **from the repository root**; outputs
(CSV/TXT/JSON) are written there.

Load the harness first (this runs nothing by itself):

```python
exec(open("analyses/load_harness.py").read()); load_harness(globals())
```

then load a script and call its entry point, e.g.

```python
exec(open("analyses/tier1_ablation.py").read())
run_tier1(cells="all"); summarize_tier1()
```

Seeds: the original 8 (`SEEDS`, from meta-seed 42) always come first; analyses that use
32 seeds add 24 distinct seeds from meta-seed 2027. Equivalence margin: Δ = 0.01 NMI,
fixed before testing.

| Script | Entry point | Paper | What it measures |
|---|---|---|---|
| `tier0_stats.py` | `python analyses/tier0_stats.py` | §5.3, §5.4, App. A | From `baselines_per_seed.csv` (no new clustering): paired CIs, per-cell std/ARI and timings, bit-majority vs. FAISS-binary identity, held-out ρ choice, gap vs. ρ |
| `make_percell_table.py` | `python analyses/make_percell_table.py baselines_per_seed.csv` | Table 9 | Per-cell NMI ± std, ARI and wall-clock as a LaTeX table |
| `tier1_ablation.py` | `run_tier1(cells="all"); summarize_tier1()` | §5.1, Table 8, App. B–C | 32-seed TOST; margin vs. random vs. full re-assignment; bit-majority + rescoring; 25% float subsample; initializer and final-pass checks; flip analysis |
| `tier1_memory.py` | `run_memory(N=1_000_000, D=1024, ks=(100,), iters=10)` | Table 1 | Peak RAM per method, one process each (Linux, reads `/proc`), with output verification |
| `tier1b_k_reddit.py` | `run_tier1b(); summarize_tier1b()` | §5.4, §6 | k = K/2 and 2K; Reddit per-class loss vs. class size |
| `tier1c_extra.py` | `run_flat_vs_binary(); run_stoprule()` | §5.3, §5.4 | FAISS float vs. binary assignment; label-free stopping rule |
| `tier1d_reddit_mechanism.py` | `run_reddit_mechanism()` | §6 | Reddit: document length, neighbourhood preservation, warm-start refinement |
| `tier1e_followup.py` | `trace_nonconverged(); fixed_seed_timing()` | App. C, §4.5 | Final-pass convergence of runs that hit the 20-iteration cap (needs `t1_diag.csv` from `tier1_ablation.py`); fixed-seed repeated timing |
| `tier1f_hardware.py` | `run_hardware_sim()` | §8 | FAISS-float timing under BLAS-kernel, SIMD and thread-count settings |
| `tier2_faiss_micro.py` | `run_faiss_micro()` | §5.3, App. D | Per-call assignment cost: FAISS index rebuild vs. search vs. our kernel |
| `hubness_diagnostic.py` | `run_hubness()` | §6 | k-occurrence skewness vs. rescoring gap |

Notes
- `tier1_ablation.py` caps the iterated final-pass check at 20 iterations, as used for the
  reported numbers; `tier1e_followup.py` traces the runs that hit that cap. The harness
  default (`FINAL_PASS = "converge"`) has no such cap.
- Timings depend on the machine and library versions; compare ratios within one run.
