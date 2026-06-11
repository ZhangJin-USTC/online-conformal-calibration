from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED = [
    "README.md",
    "requirements.txt",
    ".gitignore",
    "framework/core.py",
    "framework/methods.py",
    "framework/ACI_new_baselines.py",
    "framework/experiment.py",
    "framework/metrics.py",
    "scripts/unified_search_runner.py",
    "scripts/fixed_adaptive_refresh.py",
    "scripts/rerun_main_realdata_fixed_adaptive.py",
    "real_data/data_sources.py",
    "figures/simulation_tradeoff_main.png",
    "figures/simulation_drift_paths_location.png",
    "figures/simulation_width_reduction_main.png",
    "figures/simulation_location_center_mechanism.png",
    "figures/realdata_tradeoff_main.png",
    "figures/phoenix_rolling_coverage.png",
    "figures/pitwarp_width_reduction.png",
    "paper_ready/tables/fixed_adaptive_main_sim_table.csv",
    "paper_ready/tables/fixed_adaptive_benchmark_envelope_table.csv",
    "paper_ready/tables/fixed_adaptive_width_reduction_table.csv",
    "paper_ready/tables/fixed_adaptive_synthetic_aggregated.csv",
    "paper_ready/tables/realdata_fixed_adaptive_main_table.csv",
    "paper_ready/tables/realdata_benchmark_envelope_table.csv",
    "paper_ready/tables/realdata_fixed_adaptive_final_summary.csv",
    "docs/data_sources.md",
    "docs/methods_and_baselines_zh.md",
    "docs/paper_version.md",
]


def main() -> None:
    missing = [path for path in REQUIRED if not (ROOT / path).exists()]
    if missing:
        print("Missing required artifacts:")
        for path in missing:
            print(f"  - {path}")
        raise SystemExit(1)
    print(f"All {len(REQUIRED)} required artifacts are present.")


if __name__ == "__main__":
    main()
