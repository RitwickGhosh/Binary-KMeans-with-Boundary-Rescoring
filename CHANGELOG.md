# Changelog

## 1.0.0 — 2026-12-20 (KDD '27 camera-ready; archived as 10.5281/zenodo.25455510)

First public release, accompanying the paper (DOI 10.1145/3862868.3871144).

Changes since the version used for the paper's main tables:

- `priorwork_baselines.py`
  - `FINAL_PASS = "converge"` (default): the exact float-mean final pass is repeated,
    recomputing centroids and margins, until no point changes. `FINAL_PASS = "single"`
    (or `reproduce.py --final-pass single`) reproduces the paper's tables exactly; the
    median NMI difference is < 0.0001.
  - The `__main__` guard fires only for `python priorwork_baselines.py`, so loading the
    file with `exec()` no longer starts a full run or overwrites result files.
  - Documented the squared-Hamming weighting in `binary_kmeanspp` (behaviour unchanged).
- `reproduce.py`: new `--final-pass {converge,single}` option.
- Added `analyses/` (equivalence tests, ablations, memory measurement, diagnostics,
  appendix tables), `CITATION.cff` and `.zenodo.json`.
- `requirements.txt`: tested versions; dropped the `numpy<2` cap.
