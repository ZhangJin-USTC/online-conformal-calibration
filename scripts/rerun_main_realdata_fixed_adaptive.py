"""Rerun manuscript real-data windows with the final Fixed/Adaptive OCC rules."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK = ROOT / "framework"
for path in [FRAMEWORK]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiment import run_and_save_dataset  # noqa: E402
from methods import ACI, BaseCDF, DCP, OCC, RollingIDR, StaticPIT, WeightedDCP, scalar_adaptive_methods  # noqa: E402


TARGET_ALPHA = 0.10
OUT = ROOT / "realdata_fixed_adaptive_final"
PAPER = ROOT / "paper_ready"
FIGDIR = ROOT / "manuscript" / "occ_figures"
DATA_DIR = Path(r"D:\OCC_real_data\datasets")

RUNS = [
    {
        "label": "Seattle",
        "name": "open_meteo_seattle_daily",
        "model_type": "ridge",
        "max_eval": 2500,
        "train_frac": 0.20,
        "warm_frac": 0.45,
        "eval_start_frac": 0.70,
        "rolling_window": 500,
    },
    {
        "label": "Phoenix",
        "name": "open_meteo_phoenix_daily",
        "model_type": "ridge",
        "max_eval": 2500,
        "train_frac": 0.20,
        "warm_frac": 0.45,
        "eval_start_frac": 0.70,
        "rolling_window": 500,
    },
    {
        "label": "Jena",
        "name": "jena_climate",
        "model_type": "hgb",
        "max_eval": 2500,
        "train_frac": None,
        "warm_frac": None,
        "eval_start_frac": 0.65,
        "rolling_window": 500,
    },
    {
        "label": "Metro",
        "name": "metro_traffic",
        "model_type": "hgb",
        "max_eval": 2500,
        "train_frac": 0.20,
        "warm_frac": 0.45,
        "eval_start_frac": 0.65,
        "rolling_window": 500,
    },
    {
        "label": "OPSD",
        "name": "opsd_germany_daily",
        "model_type": "ridge",
        "max_eval": 2000,
        "train_frac": 0.20,
        "warm_frac": 0.45,
        "eval_start_frac": 0.55,
        "rolling_window": 365,
    },
]


def methods_factory() -> dict:
    methods = {
        "Base": BaseCDF(),
        "Static-PIT": StaticPIT(),
        "Rolling-IDR": RollingIDR(K=300),
        "DCP": DCP(K=300),
        "Weighted-DCP": WeightedDCP(lam=0.985, max_buffer=3000),
        "OCC-Fixed": OCC(lam=0.985, bins=70, max_history=3000, max_buffer=3000),
        "OCC-Adaptive": OCC(
            adaptive=True,
            bins=70,
            lam_min=0.95,
            lam_max=0.997,
            beta=16.0,
            tau=0.18,
            window=120,
            max_history=3000,
            max_buffer=3000,
        ),
        "ACI": ACI(alpha_target=TARGET_ALPHA, gamma=0.005),
    }
    methods.update(
        {
            key: value
            for key, value in scalar_adaptive_methods(
                alpha_target=TARGET_ALPHA,
                baseline_path=FRAMEWORK / "ACI_new_baselines.py",
            ).items()
            if key in {"DtACI", "SF-OGD", "SAOCP", "AgACI"}
        }
    )
    return methods


def run_all() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    manifest = []
    for spec in RUNS:
        run_name = f"{spec['label'].lower()}_final_fixed_adaptive"
        print(f"Running {run_name}", flush=True)
        result = run_and_save_dataset(
            spec["name"],
            out_dir=OUT,
            data_dir=DATA_DIR,
            max_eval=spec["max_eval"],
            model_type=spec["model_type"],
            alphas=(TARGET_ALPHA,),
            methods_factory=methods_factory,
            train_frac=spec["train_frac"],
            warm_frac=spec["warm_frac"],
            eval_start_frac=spec["eval_start_frac"],
            rolling_window=spec["rolling_window"],
        )
        produced = result["out"]
        target = OUT / run_name
        if produced != target:
            if target.exists():
                for child in target.iterdir():
                    child.unlink()
                target.rmdir()
            produced.rename(target)
        summary = pd.read_csv(target / "summary.csv")
        summary.insert(0, "Data set", spec["label"])
        summary.insert(1, "run_dir", str(target.relative_to(ROOT)))
        all_rows.append(summary)
        meta = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        meta["display_label"] = spec["label"]
        meta["final_occ_rules"] = {
            "fixed_lam": 0.985,
            "adaptive_lam_min": 0.95,
            "adaptive_lam_max": 0.997,
            "adaptive_beta": 16.0,
            "adaptive_tau": 0.18,
            "adaptive_window": 120,
        }
        (target / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest.append(meta)
    out = pd.concat(all_rows, ignore_index=True)
    out.to_csv(PAPER / "realdata_fixed_adaptive_final_summary.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def build_tables(summary: pd.DataFrame) -> None:
    occ = summary[summary["method"].isin(["OCC-Fixed", "OCC-Adaptive"])].copy()
    occ["Rule"] = occ["method"].str.replace("OCC-", "", regex=False)
    occ = occ.rename(
        columns={
            "coverage": "Coverage",
            "mean_width": "Width",
            "rolling_mean_abs_gap": "Rolling cov. gap",
        }
    )
    occ[["Data set", "Rule", "Coverage", "Width", "Rolling cov. gap"]].to_csv(
        PAPER / "realdata_fixed_adaptive_main_table.csv",
        index=False,
    )

    rows = []
    scalar = {"ACI", "DtACI", "SF-OGD", "SAOCP", "AgACI"}
    dist = {"Base", "Static-PIT", "Rolling-IDR", "DCP", "Weighted-DCP"}
    for data_set, sub in summary.groupby("Data set", sort=False):
        for label, methods in [
            ("OCC-Fixed", {"OCC-Fixed"}),
            ("OCC-Adaptive", {"OCC-Adaptive"}),
            ("Best distributional baseline", dist),
            ("Best scalar baseline", scalar),
        ]:
            candidates = sub[sub["method"].isin(methods)].copy()
            near = candidates[candidates["coverage"].between(0.875, 0.925)]
            if near.empty:
                near = candidates.assign(err=(candidates["coverage"] - 0.90).abs()).sort_values(["err", "mean_width"]).head(1)
            else:
                near = near.sort_values(["mean_width", "rolling_mean_abs_gap"]).head(1)
            row = near.iloc[0]
            rows.append(
                {
                    "Data set": data_set,
                    "Benchmark row": label,
                    "Method": row["method"],
                    "Coverage": row["coverage"],
                    "Width": row["mean_width"],
                    "Rolling cov. gap": row["rolling_mean_abs_gap"],
                }
            )
    pd.DataFrame(rows).to_csv(PAPER / "realdata_benchmark_envelope_table.csv", index=False)


def plot_tradeoff(summary: pd.DataFrame) -> None:
    labels = ["Seattle", "Phoenix", "Jena", "Metro"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.0))
    axes = axes.ravel()
    dist = {"Base", "Static-PIT", "Rolling-IDR", "DCP", "Weighted-DCP"}
    scalar = {"ACI", "DtACI", "SF-OGD", "SAOCP", "AgACI"}
    for ax, label in zip(axes, labels):
        sub = summary[summary["Data set"].eq(label)]
        for _, row in sub.iterrows():
            method = row["method"]
            if method == "OCC-Fixed":
                ax.scatter(row["mean_width"], row["coverage"], s=90, marker="o", color="#1f77b4", label="OCC-Fixed", zorder=4)
            elif method == "OCC-Adaptive":
                ax.scatter(row["mean_width"], row["coverage"], s=90, marker="D", facecolors="white", edgecolors="#60a5fa", linewidths=2.0, label="OCC-Adaptive", zorder=4)
            elif method in dist:
                ax.scatter(row["mean_width"], row["coverage"], s=44, marker="s", color="#6b7280", alpha=0.82, label="Distributional baselines")
            elif method in scalar:
                ax.scatter(row["mean_width"], row["coverage"], s=50, marker="^", color="#d97706", alpha=0.82, label="Scalar interval baselines")
        ax.axhline(0.90, color="#111827", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_title(label)
        ax.set_xlabel("Mean interval width")
        ax.set_ylabel("Empirical coverage")
        ax.grid(True, color="#e5e7eb", linewidth=0.8)
    handles, legend_labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for handle, item in zip(h, l):
            if item not in legend_labels:
                handles.append(handle)
                legend_labels.append(item)
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.94, bottom=0.12, wspace=0.25, hspace=0.34)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / "realdata_tradeoff_main.png", dpi=230)
    plt.close(fig)


def main() -> None:
    summary = run_all()
    build_tables(summary)
    plot_tradeoff(summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
