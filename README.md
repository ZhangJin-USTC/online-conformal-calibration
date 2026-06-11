# Online Conformal Calibration Reproducibility Package

This repository contains reproducibility code and paper-ready experimental artifacts for the project **Online Conformal Calibration under Distribution Shift**.

The repository is organized as a code and reproducibility package. It intentionally does **not** include the manuscript `.tex` source or raw public data files. Public data sources are listed with their access points.

## Repository Layout

```text
framework/              Core online calibration interface, OCC implementation, and baselines
scripts/                Experiment runner
real_data/              Public data-source registry
figures/                Figures used by the current manuscript version
paper_ready/tables/     CSV/TEX tables reported in the manuscript
docs/                   Data-source notes, method notes, environment notes, and upload checklist
reproduction/           Lightweight checks for the uploaded artifact package
```

## Methods and Baselines

The main comparison set includes:

```text
Base, Static-PIT, Rolling-IDR, DCP, Weighted-DCP,
OCC-Fixed, OCC-Adaptive,
ACI, DtACI, SF-OGD, SAOCP, AgACI
```

Implementation details are in:

- `framework/methods.py`
- `framework/ACI_new_baselines.py`
- `docs/methods_and_baselines_zh.md`

Distributional methods produce a PIT recalibration map. Scalar adaptive conformal baselines produce target-level intervals only, so PIT-based diagnostics are not reported for them.

## Installation

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

The code was developed with Python 3.10/3.11-era scientific Python packages.

## Paper-Ready Artifacts

The current manuscript tables are stored under:

```text
paper_ready/tables/
```

The current manuscript figures are stored under:

```text
figures/
```

Main manuscript mappings:

```text
Simulation summary table
  paper_ready/tables/fixed_adaptive_main_sim_table.csv

Compressed simulation benchmark table
  paper_ready/tables/fixed_adaptive_benchmark_envelope_table.csv

Simulation width-reduction table
  paper_ready/tables/fixed_adaptive_width_reduction_table.csv

Real-data OCC summary table
  paper_ready/tables/realdata_fixed_adaptive_main_table.csv

Simulation coverage-width figure
  figures/simulation_tradeoff_main.png

Simulation drift-path figure
  figures/simulation_drift_paths_location.png

Simulation width-reduction figure
  figures/simulation_width_reduction_main.png

Real-data coverage-width figure
  figures/realdata_tradeoff_main.png
```

For a lightweight artifact check, run:

```bash
python reproduction/check_artifacts.py
```

This check verifies that the uploaded table/figure/source files are present. It does not rerun the full search.

## Reproducing Experiments

The main experiment runner is:

```bash
python scripts/unified_search_runner.py
```

Full reruns can take substantial time and may download public real datasets.
The saved CSV summaries in `paper_ready/` are provided so that readers can
inspect the reported results without rerunning every experiment.

## Data

Raw real-data files are not stored in this repository. The public data sources are documented in:

```text
docs/data_sources.md
```

The file `real_data/data_sources.py` records the public sources and access
points used in the reported real-data analyses.

## Notes

- This repository is for reproducibility, not for manuscript source management.
- Full exploratory run directories and raw data caches are intentionally excluded from version control.
- Larger audit archives can be stored separately in a release, Zenodo, OSF, or a private archive if needed.
