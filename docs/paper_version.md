# Paper Version Note

This repository corresponds to the experimental results in the current internal manuscript version of **Online Conformal Calibration under Distribution Shift** prepared in June 2026.

The manuscript source `.tex` and `.bib` files are not included in this reproducibility repository. Instead, this repository includes:

- implementation code for OCC and all baselines;
- scripts used for the reported empirical comparisons and diagnostics;
- public-data download and preprocessing code;
- paper-ready CSV/TEX tables;
- figures used by the manuscript;
- appendix robustness summaries.

The main experimental tables and figures use two pre-specified OCC memory
rules throughout: `OCC-Fixed` and `OCC-Adaptive`. Older exploratory
fixed/adaptive assets are kept, when needed, under `archive_previous/` and are
not part of the current manuscript mapping.

The mapping from manuscript tables/figures to repository files is summarized in:

```text
README.md
paper_ready/tables/
figures/
```

If a public preprint or archival DOI becomes available, add it here.
