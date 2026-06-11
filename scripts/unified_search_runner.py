"""Unified OCC SOTA search runner.

This script uses the copied teacher framework in ../framework, plus the
ACI-family scalar baselines already wrapped in framework/methods.py. It runs
small, reproducible attempts and saves CSV, figures, notebooks, metadata, and
automatic reviews. It is intentionally conservative: broad searches use
alpha=0.10, while candidate reruns can use multiple alpha levels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import nbformat as nbf
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK = ROOT / "framework"
if str(FRAMEWORK) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK))

from core import Step  # noqa: E402
from experiment import load_dataset, multilevel_coverage_table, results_to_records, run_comparison, summary_table  # noqa: E402
from make_figures import create_dataset_figures  # noqa: E402
from methods import ACI, BaseCDF, DCP, OCC, RollingIDR, StaticPIT, WeightedDCP, scalar_adaptive_methods  # noqa: E402


TARGET_ALPHA = 0.10
DEFAULT_DATA_DIR = ROOT / "data" / "datasets"


@dataclass(frozen=True)
class MethodGrid:
    slow_lam: float = 0.998
    fixed_lam: float = 0.985
    adaptive_lam_min: float = 0.90
    adaptive_lam_max: float = 0.999
    adaptive_tau: float = 0.14
    adaptive_window: int = 180
    baseline_k: int = 500
    bins: int = 70
    history: int = 3000
    aci_gamma: float = 0.005
    include_scalar: bool = True

    @property
    def buffer(self) -> int:
        n_eff = int(round(1.0 / max(1e-6, 1.0 - self.slow_lam)))
        return max(500, min(self.history, 5 * n_eff))


@dataclass(frozen=True)
class Attempt:
    kind: str
    name: str
    dataset: str = ""
    sim_scenario: str = ""
    seed: int = 0
    sim_warmup: int = 350
    sim_pre_online: int = 0
    model_type: str = "ridge"
    max_eval: int = 2500
    train_frac: float | None = 0.20
    warm_frac: float | None = 0.45
    eval_start_frac: float | None = 0.70
    rolling_window: int | None = 500
    alphas: tuple[float, ...] = (0.10,)
    method_grid: MethodGrid = MethodGrid()


def utc_stamp() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def methods_factory(grid: MethodGrid):
    def factory():
        buffer = grid.buffer
        methods = {
            "Base": BaseCDF(),
            "Static-PIT": StaticPIT(),
            "OCC-Fixed": OCC(lam=grid.fixed_lam, bins=grid.bins, max_history=grid.history, max_buffer=buffer),
            "OCC-Adaptive": OCC(
                adaptive=True,
                bins=grid.bins,
                lam_min=grid.adaptive_lam_min,
                lam_max=grid.adaptive_lam_max,
                tau=grid.adaptive_tau,
                window=grid.adaptive_window,
                max_history=grid.history,
                max_buffer=buffer,
            ),
            "Rolling-IDR": RollingIDR(K=grid.baseline_k),
            "DCP": DCP(K=grid.baseline_k),
            "Weighted-DCP": WeightedDCP(lam=grid.slow_lam, max_buffer=buffer),
            "ACI": ACI(alpha_target=TARGET_ALPHA, gamma=grid.aci_gamma),
        }
        if grid.include_scalar:
            methods.update(scalar_adaptive_methods(alpha_target=TARGET_ALPHA, baseline_path=FRAMEWORK / "ACI_new_baselines.py"))
        return methods

    return factory


def _sim_shift(scenario: str, idx: np.ndarray, total: int) -> np.ndarray:
    x = idx / max(1, total - 1)
    if scenario == "stationary":
        return np.zeros_like(x)
    if scenario == "location":
        return np.full_like(x, 0.85, dtype=float)
    if scenario == "gradual":
        return 1.6 / (1.0 + np.exp(-10.0 * (x - 0.50))) - 0.8
    if scenario == "cycle":
        return 0.85 * np.sin(2.0 * np.pi * 2.5 * x) + 0.35 * np.sin(2.0 * np.pi * 7.0 * x)
    if scenario == "abrupt":
        return np.where(x < 0.48, -0.45, 1.15)
    if scenario == "bursty":
        shift = 0.20 * np.sin(2.0 * np.pi * 1.5 * x)
        for center, amp, width in [(0.30, 1.0, 0.035), (0.58, -1.15, 0.045), (0.80, 0.9, 0.030)]:
            shift += amp * np.exp(-0.5 * ((x - center) / width) ** 2)
        return shift
    raise ValueError(f"Unknown simulation scenario {scenario!r}")


def synthetic_dataset(
    scenario: str,
    seed: int,
    n_warmup: int = 350,
    n_pre_online: int = 0,
    n_online: int = 1600,
) -> dict:
    """Generate PIT steps with controlled location drift and base miscalibration.

    The base model predicts N(0, 1), while the realized Y_t follows a
    time-varying shifted and slightly scale-miscalibrated distribution. This
    keeps the base inverse simple and lets the methods compete on online
    recalibration rather than base-model fitting.
    """
    rng = np.random.default_rng(seed)
    total = n_warmup + n_pre_online + n_online
    idx = np.arange(total)
    shift = _sim_shift(scenario, idx, total)
    if scenario == "location":
        scale = np.ones(total)
    else:
        scale = 1.0 + 0.18 * np.sin(2.0 * np.pi * idx / max(1, total))
    if scenario in {"abrupt", "bursty"}:
        scale += 0.12 * (shift > 0.7)
    if scenario == "location":
        eps = rng.normal(size=total)
    else:
        eps = rng.standard_t(df=6, size=total) / np.sqrt(6 / 4)
    y = shift + scale * eps
    u = np.clip(norm.cdf(y), 1e-6, 1.0 - 1e-6)

    def inv(p):
        p_arr = np.asarray(p, dtype=float)
        out = norm.ppf(np.clip(p_arr, 1e-6, 1.0 - 1e-6))
        return float(out) if np.ndim(p) == 0 else out

    steps = [Step(t=int(t), u=float(u[t]), y=float(y[t]), F_t_inv=inv) for t in range(total)]
    return {
        "warmup": steps[:n_warmup],
        "pre_online": steps[n_warmup : n_warmup + n_pre_online],
        "online": steps[n_warmup + n_pre_online :],
        "meta": {
            "requested_name": f"synthetic_{scenario}",
            "dataset": f"synthetic_{scenario}",
            "label": f"Synthetic {scenario} drift",
            "n_total": int(total),
            "train_end": 0,
            "warm_end": int(n_warmup),
            "report_start": int(n_warmup + n_pre_online),
            "eval_end": int(total),
            "n_warmup": int(n_warmup),
            "n_pre_online": int(n_pre_online),
            "n_online": int(n_online),
            "model_type": "oracle_base_normal",
            "scenario": scenario,
            "seed": int(seed),
            "true_shift_mean_online": float(np.mean(shift[n_warmup + n_pre_online :])),
            "true_shift_sd_online": float(np.std(shift[n_warmup + n_pre_online :])),
        },
    }


def make_notebook(run_dir: Path) -> Path:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell("# OCC SOTA search attempt\n\nSaved CSV/figure viewer."),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n"
            f"root = Path(r'{run_dir}')\n"
            "summary = pd.read_csv(root / 'summary.csv')\n"
            "multi = pd.read_csv(root / 'multilevel_coverage.csv') if (root / 'multilevel_coverage.csv').exists() else None\n"
            "records = pd.read_csv(root / 'records.csv')\n"
            "display(summary)\n"
            "if multi is not None: display(multi)\n"
            "for name in ['coverage_width.png','rolling_coverage.png','rolling_abs_gap.png','center_shift.png']:\n"
            "    p = root / name\n"
            "    if p.exists():\n"
            "        print(name)\n"
            "        display(Image(filename=str(p)))\n"
        ),
    ]
    out = run_dir / f"{run_dir.name}.ipynb"
    nbf.write(nb, out)
    return out


def score(summary: pd.DataFrame, multi: pd.DataFrame | None = None) -> dict:
    df = summary.copy()
    occ = df[df["method"].str.startswith("OCC", na=False)].copy()
    non = df[~df["method"].str.startswith("OCC", na=False)].copy()
    if occ.empty or non.empty:
        return {"status": "insufficient"}
    near = occ[occ["coverage"].between(0.88, 0.92)].copy()
    if near.empty:
        near = occ.copy()
    near["score"] = (near["coverage"] - 0.90).abs() + 0.7 * near["rolling_mean_abs_gap"].fillna(0.2) + 0.001 * near["mean_width"]
    best = near.sort_values("score").iloc[0]
    non_near = non[non["coverage"].between(0.88, 0.92)].copy()
    if non_near.empty:
        non_near = non.copy()
    best_non_width = float(non_near["mean_width"].min())
    best_non_roll = float(non_near["rolling_mean_abs_gap"].min())
    width_adv = best_non_width - float(best["mean_width"])
    roll_adv = best_non_roll - float(best["rolling_mean_abs_gap"])
    multi_gap = None
    if multi is not None and "avg_gap" in multi.columns:
        row = multi[multi["method"].eq(best["method"])]
        if not row.empty:
            multi_gap = float(row["avg_gap"].iloc[0])
    status = "candidate" if abs(float(best["coverage"]) - 0.90) <= 0.025 and (width_adv > 0 or roll_adv > 0) else "weak"
    return {
        "status": status,
        "best_occ": str(best["method"]),
        "coverage": float(best["coverage"]),
        "width": float(best["mean_width"]),
        "rolling_gap": float(best["rolling_mean_abs_gap"]),
        "width_adv_vs_nonocc": width_adv,
        "rolling_adv_vs_nonocc": roll_adv,
        "multi_gap": multi_gap,
    }


def write_review(run_dir: Path, attempt: Attempt, score_info: dict, summary: pd.DataFrame, multi: pd.DataFrame) -> None:
    lines = [
        "# Automatic Review",
        "",
        "## Attempt",
        "",
        "```json",
        json.dumps(asdict(attempt), indent=2),
        "```",
        "",
        "## Score",
        "",
        "```json",
        json.dumps(score_info, indent=2),
        "```",
        "",
        "## Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Multi-alpha",
        "",
        multi.to_markdown(index=False),
        "",
        "## Notes",
        "",
        "- Candidate requires near-target coverage before width is interpreted as an advantage.",
        "- Scalar adaptive baselines are interval-only; PIT metrics are not comparable for them.",
        "- If this run is weak, inspect whether OCC undercovers, scalar baselines are much wider, or the base model is already well-calibrated.",
    ]
    (run_dir / "review.md").write_text("\n".join(lines), encoding="utf-8-sig")


def load_attempt_dataset(attempt: Attempt, data_dir: Path) -> dict:
    if attempt.kind.startswith("sim"):
        return synthetic_dataset(
            scenario=attempt.sim_scenario,
            seed=attempt.seed,
            n_warmup=attempt.sim_warmup,
            n_pre_online=attempt.sim_pre_online,
            n_online=attempt.max_eval,
        )
    return load_dataset(
        attempt.dataset,
        data_dir=data_dir,
        max_eval=attempt.max_eval,
        model_type=attempt.model_type,
        train_frac=attempt.train_frac,
        warm_frac=attempt.warm_frac,
        eval_start_frac=attempt.eval_start_frac,
    )


def run_attempt(attempt: Attempt, out_root: Path, data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    run_dir = out_root / attempt.name
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    manifest = {
        "status": "running",
        "created_at": utc_stamp(),
        "attempt": asdict(attempt),
        "framework_dir": str(FRAMEWORK),
        "data_dir": str(data_dir),
        "output_dir": str(run_dir),
        "code_provenance": {
            "unified_search_runner.py": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            "framework/experiment.py": {
                "path": str(FRAMEWORK / "experiment.py"),
                "sha256": sha256_file(FRAMEWORK / "experiment.py"),
            },
            "framework/methods.py": {
                "path": str(FRAMEWORK / "methods.py"),
                "sha256": sha256_file(FRAMEWORK / "methods.py"),
            },
            "framework/core.py": {
                "path": str(FRAMEWORK / "core.py"),
                "sha256": sha256_file(FRAMEWORK / "core.py"),
            },
            "framework/ACI_new_baselines.py": {
                "path": str(FRAMEWORK / "ACI_new_baselines.py"),
                "sha256": sha256_file(FRAMEWORK / "ACI_new_baselines.py"),
            },
        },
        "baseline_families": {
            "occ_distributional": ["OCC-Fixed", "OCC-Adaptive"],
            "distributional_baselines": ["Base", "Static-PIT", "Rolling-IDR", "DCP", "Weighted-DCP"],
            "scalar_interval_baselines": ["ACI", "DtACI", "SF-OGD", "SAOCP", "AgACI"],
        },
    }
    write_json(run_dir / "run_manifest.json", manifest)
    write_json(run_dir / "status.json", {"status": "running", "updated_at": utc_stamp()})
    try:
        ds = load_attempt_dataset(attempt, data_dir)
        results = run_comparison(ds, alphas=attempt.alphas, methods_factory=methods_factory(attempt.method_grid))
        y = np.array([s.y for s in ds["online"]], dtype=float)
        summary = summary_table(results, y, alpha_main=TARGET_ALPHA, rolling_window=attempt.rolling_window).reset_index()
        multi = multilevel_coverage_table(results, y, alphas=attempt.alphas).reset_index()
        records = results_to_records(ds, results, attempt.alphas)
        summary.to_csv(run_dir / "summary.csv", index=False)
        multi.to_csv(run_dir / "multilevel_coverage.csv", index=False)
        records.to_csv(run_dir / "records.csv", index=False)
        metadata = dict(ds["meta"])
        metadata["attempt"] = asdict(attempt)
        metadata["elapsed_s"] = time.perf_counter() - t0
        (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        create_dataset_figures(run_dir, alpha=TARGET_ALPHA, window=attempt.rolling_window)
        make_notebook(run_dir)
        score_info = score(summary, multi)
        write_review(run_dir, attempt, score_info, summary, multi)
        manifest.update(
            {
                "status": "success",
                "completed_at": utc_stamp(),
                "elapsed_s": time.perf_counter() - t0,
                "dataset_meta": ds["meta"],
                "score": score_info,
                "outputs": [
                    "summary.csv",
                    "multilevel_coverage.csv",
                    "records.csv",
                    "metadata.json",
                    "review.md",
                    f"{run_dir.name}.ipynb",
                ],
            }
        )
        write_json(run_dir / "run_manifest.json", manifest)
        write_json(run_dir / "status.json", {"status": "success", "updated_at": utc_stamp(), "score": score_info})
        return {"run_dir": str(run_dir), **score_info, "elapsed_s": time.perf_counter() - t0}
    except Exception as exc:
        failure = {
            "status": "failed",
            "updated_at": utc_stamp(),
            "exception_type": exc.__class__.__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "attempt": asdict(attempt),
            "elapsed_s": time.perf_counter() - t0,
        }
        (run_dir / "FAILED.txt").write_text(failure["traceback"], encoding="utf-8-sig")
        append_jsonl(run_dir / "failures.jsonl", failure)
        write_json(run_dir / "status.json", failure)
        manifest.update(failure)
        write_json(run_dir / "run_manifest.json", manifest)
        return {"run_dir": str(run_dir), "status": "failed", "error": str(exc), "elapsed_s": time.perf_counter() - t0}


def attempt_plan() -> list[Attempt]:
    grids = [
        MethodGrid(slow_lam=0.998, fixed_lam=0.985, adaptive_tau=0.14, baseline_k=500, include_scalar=True),
        MethodGrid(slow_lam=0.995, fixed_lam=0.980, adaptive_lam_min=0.92, adaptive_lam_max=0.998, adaptive_tau=0.16, adaptive_window=160, baseline_k=300, include_scalar=True),
        MethodGrid(slow_lam=0.990, fixed_lam=0.975, adaptive_lam_min=0.90, adaptive_lam_max=0.997, adaptive_tau=0.18, adaptive_window=120, baseline_k=200, include_scalar=True),
    ]
    specs = [
        ("open_meteo_seattle_daily", "ridge", 2500, 0.70, 500),
        ("open_meteo_phoenix_daily", "ridge", 2500, 0.70, 500),
        ("open_meteo_phoenix_daily", "ridge", 2500, 0.75, 500),
        ("open_meteo_berlin_daily", "ridge", 2500, 0.70, 500),
        ("open_meteo_chicago_daily", "ridge", 2500, 0.70, 500),
        ("open_meteo_denver_daily", "ridge", 2500, 0.70, 500),
        ("open_meteo_miami_daily", "ridge", 2500, 0.70, 500),
        ("open_meteo_atlanta_daily", "ridge", 2500, 0.70, 500),
        ("open_meteo_london_daily", "ridge", 2500, 0.70, 500),
        ("open_meteo_sydney_daily", "ridge", 2500, 0.70, 500),
        ("opsd_germany_daily", "ridge", 2000, 0.55, 365),
        ("opsd_germany_daily", "ridge", 2000, 0.60, 365),
        ("pjme_hourly", "ridge", 2500, 0.60, 500),
        ("pjme_hourly", "ridge", 2500, 0.70, 500),
        ("jena_climate", "hgb", 2500, 0.65, 500),
        ("beijing_pm25", "hgb", 2500, 0.65, 500),
        ("metro_traffic", "hgb", 2500, 0.65, 500),
        ("air_quality", "hgb", 2500, 0.65, 500),
        ("household_power_fixed", "ridge", 2500, 0.65, 500),
        ("appliances", "ridge", 2500, 0.65, 500),
        ("ett_h1", "ridge", 2500, 0.65, 500),
        ("electricity_load_uci", "ridge", 2500, 0.65, 500),
    ]
    out: list[Attempt] = []
    for dataset, model, max_eval, eval_start, window in specs:
        for idx, grid in enumerate(grids, start=1):
            out.append(
                Attempt(
                    kind="real",
                    name=f"{dataset}__{model}__eval{max_eval}__start{str(eval_start).replace('.', 'p')}__grid{idx}",
                    dataset=dataset,
                    model_type=model,
                    max_eval=max_eval,
                    eval_start_frac=eval_start,
                    rolling_window=window,
                    alphas=(0.10,),
                    method_grid=grid,
                )
            )
    # Full-alpha confirmations for previously strong candidates.
    for dataset, model, max_eval, eval_start, window, grid in [
        ("open_meteo_seattle_daily", "ridge", 2500, 0.70, 500, grids[0]),
        ("open_meteo_phoenix_daily", "ridge", 2500, 0.75, 500, grids[2]),
        ("opsd_germany_daily", "ridge", 2000, 0.55, 365, grids[1]),
    ]:
        out.append(
            Attempt(
                kind="real_fullalpha",
                name=f"{dataset}__{model}__fullalpha__start{str(eval_start).replace('.', 'p')}",
                dataset=dataset,
                model_type=model,
                max_eval=max_eval,
                eval_start_frac=eval_start,
                rolling_window=window,
                alphas=(0.05, 0.10, 0.20, 0.30, 0.50),
                method_grid=grid,
            )
        )
    sim_grids = [
        MethodGrid(slow_lam=0.998, fixed_lam=0.985, adaptive_tau=0.14, baseline_k=500, include_scalar=True),
        MethodGrid(slow_lam=0.995, fixed_lam=0.975, adaptive_lam_min=0.90, adaptive_lam_max=0.998, adaptive_tau=0.16, adaptive_window=120, baseline_k=300, include_scalar=True),
    ]
    for scenario in ["stationary", "gradual", "cycle", "abrupt", "bursty"]:
        for seed in range(8):
            grid = sim_grids[seed % len(sim_grids)]
            out.append(
                Attempt(
                    kind="simulation",
                    name=f"synthetic_{scenario}__seed{seed:02d}__grid{1 + seed % len(sim_grids)}",
                    sim_scenario=scenario,
                    seed=seed,
                    max_eval=1600,
                    rolling_window=300,
                    alphas=(0.10,),
                    method_grid=grid,
                )
            )
    for scenario, grid in [("gradual", sim_grids[0]), ("cycle", sim_grids[1]), ("abrupt", sim_grids[1]), ("bursty", sim_grids[1])]:
        out.append(
            Attempt(
                kind="simulation_fullalpha",
                name=f"synthetic_{scenario}__seed99__fullalpha",
                sim_scenario=scenario,
                seed=99,
                max_eval=1800,
                rolling_window=300,
                alphas=(0.05, 0.10, 0.20, 0.30, 0.50),
                method_grid=grid,
            )
        )
    localized_grids = [
        MethodGrid(slow_lam=0.997, fixed_lam=0.980, adaptive_lam_min=0.88, adaptive_lam_max=0.998, adaptive_tau=0.14, adaptive_window=100, baseline_k=260, include_scalar=True),
        MethodGrid(slow_lam=0.995, fixed_lam=0.970, adaptive_lam_min=0.86, adaptive_lam_max=0.997, adaptive_tau=0.12, adaptive_window=80, baseline_k=180, include_scalar=True),
        MethodGrid(slow_lam=0.990, fixed_lam=0.955, adaptive_lam_min=0.82, adaptive_lam_max=0.995, adaptive_tau=0.10, adaptive_window=60, baseline_k=120, include_scalar=True),
    ]
    for scenario in ["gradual", "cycle", "abrupt", "bursty"]:
        for seed in range(10):
            grid = localized_grids[seed % len(localized_grids)]
            out.append(
                Attempt(
                    kind="simulation_localized",
                    name=f"localized_{scenario}__seed{seed:02d}__grid{1 + seed % len(localized_grids)}",
                    sim_scenario=scenario,
                    seed=1000 + seed,
                    sim_warmup=300,
                    sim_pre_online=650,
                    max_eval=900,
                    rolling_window=180,
                    alphas=(0.10,),
                    method_grid=grid,
                )
            )
    for dataset in ["open_meteo_seattle_daily", "open_meteo_phoenix_daily", "open_meteo_denver_daily", "open_meteo_miami_daily", "pjme_hourly", "opsd_germany_daily"]:
        for eval_start in [0.60, 0.75, 0.80]:
            out.append(
                Attempt(
                    kind="real_split",
                    name=f"{dataset}__ridge__eval2200__start{str(eval_start).replace('.', 'p')}__splitprobe",
                    dataset=dataset,
                    model_type="ridge",
                    max_eval=2200 if dataset != "opsd_germany_daily" else 1800,
                    eval_start_frac=eval_start,
                    rolling_window=500 if dataset != "opsd_germany_daily" else 365,
                    alphas=(0.10,),
                    method_grid=localized_grids[1],
                )
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=str(ROOT / "runs" / "auto_search"))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--max-hours", type=float, default=3.0)
    parser.add_argument("--max-runs", type=int, default=999)
    parser.add_argument("--start-index", type=int, default=1, help="1-based index into the attempt plan.")
    parser.add_argument("--kind-filter", default="", help="Optional comma-separated attempt kind prefixes, e.g. real,simulation.")
    parser.add_argument("--name-regex", default="", help="Optional regex over attempt names.")
    args = parser.parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(
        out_root / "search_manifest.json",
        {
            "status": "running",
            "created_at": utc_stamp(),
            "out_root": str(out_root),
            "data_dir": str(Path(args.data_dir)),
            "max_hours": args.max_hours,
            "max_runs": args.max_runs,
            "start_index": args.start_index,
            "kind_filter": args.kind_filter,
            "name_regex": args.name_regex,
            "script": str(Path(__file__).resolve()),
        },
    )
    deadline = time.time() + args.max_hours * 3600.0
    rows = []
    plan = attempt_plan()
    if args.kind_filter.strip():
        prefixes = tuple(k.strip() for k in args.kind_filter.split(",") if k.strip())
        plan = [a for a in plan if a.kind.startswith(prefixes)]
    if args.name_regex.strip():
        rx = re.compile(args.name_regex)
        plan = [a for a in plan if rx.search(a.name)]
    selected = plan[max(0, args.start_index - 1) : max(0, args.start_index - 1) + args.max_runs]
    for i, attempt in enumerate(selected, start=args.start_index):
        if time.time() >= deadline:
            break
        print(f"[{i}/{len(plan)}] {attempt.name}", flush=True)
        result = run_attempt(attempt, out_root, Path(args.data_dir))
        result["attempt_name"] = attempt.name
        result["attempt_kind"] = attempt.kind
        result["plan_index"] = i
        rows.append(result)
        pd.DataFrame(rows).to_csv(out_root / "search_progress.csv", index=False)
    report = pd.DataFrame(rows)
    report.to_csv(out_root / "search_report.csv", index=False)
    if not report.empty:
        (out_root / "search_report.md").write_text(report.to_markdown(index=False), encoding="utf-8-sig")
    write_json(
        out_root / "search_manifest.json",
        {
            "status": "complete",
            "completed_at": utc_stamp(),
            "out_root": str(out_root),
            "data_dir": str(Path(args.data_dir)),
            "max_hours": args.max_hours,
            "max_runs": args.max_runs,
            "start_index": args.start_index,
            "kind_filter": args.kind_filter,
            "name_regex": args.name_regex,
            "n_attempted": int(len(report)),
            "script": str(Path(__file__).resolve()),
        },
    )
    print(f"saved {out_root / 'search_report.csv'}", flush=True)


if __name__ == "__main__":
    main()
