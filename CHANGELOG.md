# Changelog

This file records changes to the **public repository package**, not changes to the scientific findings in the paper.

## Initial public package — 11 December 2026

- Added a multi-cell Jupyter notebook for the DBLP and LastFM MAPLE implementations.
- Exposed a dataset selector and dataset-specific published learning rates.
- Kept the two-layer R-GCN encoder, algebraic path support, Top-K controller, candidate-tail attention, training and evaluation utilities.
- Included seeded split construction, target/reverse masking, graph audits, and raw-logit sampled ranking.
- Added local dataset configuration, software dependency notes, and documentation.
- Documented the distinction between included code, manuscript specifications, and experiments not yet released.

**Verification note:** The initial notebook was syntax and notebook-format checked. It was not independently executed against the archived final experimental data in the package-building environment.

## Planned documentation and code additions

IMDb, MovieLens and HGB-Freebase implementations, plus matched baselines and ablation utilities, may be added after their final protocols have been reconciled and checked. Planned items are not present until committed.
