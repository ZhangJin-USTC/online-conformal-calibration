"""Online experiment loop and data adapter for SOTA OCC comparisons.

The framework runs all methods through the same Step interface:
  - u_t = F_t(y_t), the PIT value under the base predictive CDF;
  - y_t, the realized response in original units;
  - F_t_inv, the base predictive quantile function.

This file reuses the existing manuscript real-data pipeline to construct
Step objects, then evaluates OCC against Static-PIT, Rolling-IDR, DCP,
Weighted-DCP, and ACI.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from core import OnlineMethod, Step
from methods import ACI, BaseCDF, DCP, OCC, RollingIDR, ScalarAdaptiveCP, StaticPIT, WeightedDCP, scalar_adaptive_methods
import metrics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "datasets"
DEFAULT_OUT_DIR = ROOT / "outputs" / "sota_occ"
DEFAULT_ALPHAS = (0.05, 0.10, 0.20, 0.30, 0.50)


DATASET_ALIASES = {
    "phoenix": "open_meteo_phoenix_daily",
    "phoenix_weather": "open_meteo_phoenix_daily",
    "gefcom2014_load": "pjme_hourly",
    "pjm_load": "pjme_hourly",
}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_pipeline_module():
    """Return the repository real-data module, with long datasets registered."""
    long_candidates = [ROOT / "real_data" / "occ_long_drift_experiments.py"]
    for path in long_candidates:
        if path.exists():
            long_mod = _load_module(path, "occ_existing_long")
            if hasattr(long_mod, "register_long_datasets"):
                long_mod.register_long_datasets()
            setattr(long_mod.occ, "__occ_pipeline_path__", str(path))
            return long_mod.occ

    real_candidates = [ROOT / "real_data" / "occ_real_data_experiments.py"]
    for path in real_candidates:
        if path.exists():
            mod = _load_module(path, "occ_existing_real")
            setattr(mod, "__occ_pipeline_path__", str(path))
            return mod

    raise FileNotFoundError("Could not find the existing OCC real-data pipeline.")


def _normal_step(t: int, y: float, mu: float, sigma: float) -> Step:
    u = float(np.clip(norm.cdf((y - mu) / sigma), 1e-6, 1.0 - 1e-6))

    def F_t_inv(p, _mu=float(mu), _sigma=float(sigma)):
        p_arr = np.asarray(p, dtype=float)
        out = _mu + _sigma * norm.ppf(np.clip(p_arr, 1e-6, 1.0 - 1e-6))
        return float(out) if np.ndim(p) == 0 else out

    return Step(t=int(t), u=u, y=float(y), F_t_inv=F_t_inv)


def load_dataset(
    name: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    max_eval: int = 2500,
    model_type: str = "hgb",
    train_frac: float | None = None,
    warm_frac: float | None = None,
    eval_start_frac: float | None = None,
) -> dict:
    """Construct warmup, pre-online, and reported-online Step streams.

    The split mirrors the manuscript protocol. Warmup initializes methods.
    The optional pre-online segment updates online methods but is not reported;
    this is needed for datasets whose reported window starts after the warmup
    endpoint. Static-PIT ignores these updates by design.
    """
    occ = _load_pipeline_module()
    dataset = DATASET_ALIASES.get(name, name)
    if dataset not in occ.LOADERS:
        raise KeyError(f"Unknown dataset {name!r}. Available keys: {sorted(occ.LOADERS)}")

    dt, X, y, label = occ.LOADERS[dataset](Path(data_dir))
    X = X.reset_index(drop=True)
    y = np.asarray(y, dtype=float)

    defaults = occ.DATASET_SPLIT_DEFAULTS.get(dataset, {})
    if train_frac is None:
        train_frac = defaults.get("train_frac", 0.25)
    if warm_frac is None:
        warm_frac = defaults.get("warm_frac", 0.40)
    if eval_start_frac is None:
        eval_start_frac = defaults.get("eval_start_frac", None)
    split = occ.choose_split(
        len(y),
        max_eval=max_eval,
        train_frac=train_frac,
        warm_frac=warm_frac,
        eval_start_frac=eval_start_frac,
    )
    if max_eval is not None and max_eval > 0:
        split.eval_end = min(split.eval_end, split.report_start + int(max_eval))

    X_train = X.iloc[: split.train_end]
    y_train = y[: split.train_end]
    X_all = X.iloc[: split.eval_end]
    model = occ.fit_base_model(X_train, y_train, model_type)
    model.fit(X_train, y_train)
    mu_all = model.predict(X_all)
    sigma = float(np.std(y_train - mu_all[: split.train_end], ddof=1))
    sigma = max(sigma, 1e-3)

    warmup = [_normal_step(t, y[t], mu_all[t], sigma) for t in range(split.train_end, split.warm_end)]
    pre_online = [_normal_step(t, y[t], mu_all[t], sigma) for t in range(split.warm_end, split.report_start)]
    online = [_normal_step(t, y[t], mu_all[t], sigma) for t in range(split.report_start, split.eval_end)]

    return {
        "warmup": warmup,
        "pre_online": pre_online,
        "online": online,
        "meta": {
            "requested_name": name,
            "dataset": dataset,
            "label": label,
            "n_total": int(len(y)),
            "train_end": int(split.train_end),
            "warm_end": int(split.warm_end),
            "report_start": int(split.report_start),
            "eval_end": int(split.eval_end),
            "n_warmup": len(warmup),
            "n_pre_online": len(pre_online),
            "n_online": len(online),
            "sigma": sigma,
            "model_type": model_type,
            "data_dir": str(Path(data_dir)),
            "pipeline_module_path": str(getattr(occ, "__occ_pipeline_path__", getattr(occ, "__file__", ""))),
            "train_frac": train_frac,
            "warm_frac": warm_frac,
            "eval_start_frac": eval_start_frac,
        },
    }


@dataclass
class MethodResult:
    name: str
    intervals_by_alpha: dict
    calibrated_pit: np.ndarray | None
    runtime_sec: float


def _silent_update(method: OnlineMethod, steps: Sequence[Step], alphas: Sequence[float]) -> None:
    """Advance a method through unreported online steps."""
    for step in steps:
        method.update(step)


def run_one_method(
    method: OnlineMethod,
    warmup: Sequence[Step],
    online: Sequence[Step],
    alphas: Sequence[float],
    pre_online: Sequence[Step] | None = None,
) -> MethodResult:
    import time

    t0 = time.perf_counter()
    method.warmup(warmup)
    if pre_online:
        _silent_update(method, pre_online, alphas)

    T_online = len(online)
    intervals = {a: (np.zeros(T_online), np.zeros(T_online)) for a in alphas}
    calibrated_pit = np.zeros(T_online)
    produces_g = True
    try:
        method.predict_g(np.array([0.5]))
    except NotImplementedError:
        produces_g = False
        calibrated_pit = None

    for i, step in enumerate(online):
        for alpha in alphas:
            L, U = method.predict_interval(step.F_t_inv, alpha)
            intervals[alpha][0][i] = L
            intervals[alpha][1][i] = U
        if produces_g:
            calibrated_pit[i] = float(method.predict_g(np.array([step.u]))[0])
        method.update(step)

    return MethodResult(
        name=method.name,
        intervals_by_alpha=intervals,
        calibrated_pit=calibrated_pit,
        runtime_sec=time.perf_counter() - t0,
    )


def _run_aci_multi(template: ACI, dataset: dict, alphas: Sequence[float]) -> MethodResult:
    import copy
    import time

    t0 = time.perf_counter()
    warmup = dataset["warmup"]
    pre_online = dataset.get("pre_online", [])
    online = dataset["online"]
    T = len(online)
    intervals = {}
    for alpha in alphas:
        m = copy.deepcopy(template)
        m.alpha_target = alpha
        m.alpha_t = alpha
        for step in list(warmup) + list(pre_online):
            m.predict_interval(step.F_t_inv, alpha)
            m.update(step)
        L_arr = np.zeros(T)
        U_arr = np.zeros(T)
        for i, step in enumerate(online):
            L, U = m.predict_interval(step.F_t_inv, alpha)
            L_arr[i], U_arr[i] = L, U
            m.update(step)
        intervals[alpha] = (L_arr, U_arr)
    return MethodResult(name="ACI", intervals_by_alpha=intervals, calibrated_pit=None, runtime_sec=time.perf_counter() - t0)


def _run_interval_only_multi(template: OnlineMethod, dataset: dict, alphas: Sequence[float]) -> MethodResult:
    import copy
    import time

    t0 = time.perf_counter()
    warmup = dataset["warmup"]
    pre_online = dataset.get("pre_online", [])
    online = dataset["online"]
    T = len(online)
    intervals = {}
    display_name = template.name
    for alpha in alphas:
        m = copy.deepcopy(template)
        if hasattr(m, "set_alpha_target"):
            m.set_alpha_target(alpha)
        elif hasattr(m, "alpha_target"):
            m.alpha_target = alpha
        for step in list(warmup) + list(pre_online):
            m.predict_interval(step.F_t_inv, alpha)
            m.update(step)
        L_arr = np.zeros(T)
        U_arr = np.zeros(T)
        for i, step in enumerate(online):
            L, U = m.predict_interval(step.F_t_inv, alpha)
            L_arr[i], U_arr[i] = L, U
            m.update(step)
        intervals[alpha] = (L_arr, U_arr)
    return MethodResult(name=display_name, intervals_by_alpha=intervals, calibrated_pit=None, runtime_sec=time.perf_counter() - t0)


def default_methods_factory() -> dict[str, OnlineMethod]:
    slow_lam = 0.995
    fixed_lam = 0.975
    K = int(round(1.0 / (1.0 - slow_lam)))
    buffer = 5 * K
    return {
        "Base": BaseCDF(),
        "OCC-Fixed": OCC(lam=fixed_lam, bins=70, max_buffer=buffer, max_history=3000),
        "OCC-Adaptive": OCC(
            adaptive=True,
            bins=70,
            lam_min=0.90,
            lam_max=0.997,
            tau=0.18,
            beta=35.0,
            window=120,
            max_history=3000,
            max_buffer=buffer,
        ),
        "Static-PIT": StaticPIT(),
        "Rolling-IDR": RollingIDR(K=K),
        "DCP": DCP(K=K),
        "Weighted-DCP": WeightedDCP(lam=slow_lam, max_buffer=buffer),
        "ACI": ACI(alpha_target=0.10, gamma=0.005),
    }


def full_methods_factory(
    include_scalar_baselines: bool = True,
    baseline_path: str | Path | None = None,
) -> dict[str, OnlineMethod]:
    methods = default_methods_factory()
    if include_scalar_baselines:
        methods.update(scalar_adaptive_methods(alpha_target=0.10, baseline_path=baseline_path))
    return methods


def run_comparison(
    dataset: dict,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    methods_factory: Callable[[], dict[str, OnlineMethod]] | None = None,
) -> dict[str, MethodResult]:
    if methods_factory is None:
        methods_factory = default_methods_factory
    methods = methods_factory()

    results = {}
    for name, method in methods.items():
        if isinstance(method, ACI):
            results[name] = _run_aci_multi(method, dataset, alphas)
        elif getattr(method, "interval_only", False):
            results[name] = _run_interval_only_multi(method, dataset, alphas)
        else:
            results[name] = run_one_method(
                method,
                dataset["warmup"],
                dataset["online"],
                alphas,
                pre_online=dataset.get("pre_online", []),
            )
    return results


def summary_table(
    results: dict[str, MethodResult],
    y: np.ndarray,
    alpha_main: float = 0.10,
    pit_metric: str = "ks",
    rolling_window: int | None = None,
) -> pd.DataFrame:
    rows = []
    if rolling_window is None:
        rolling_window = min(500, max(50, int(len(y) // 5))) if len(y) else 50
    for name, r in results.items():
        L, U = r.intervals_by_alpha[alpha_main]
        coverage = float(np.mean((L <= y) & (y <= U)))
        cov_err = metrics.marginal_coverage_error(y, L, U, alpha_main)
        width = metrics.interval_width(L, U)
        rolling = metrics.rolling_coverage(y, L, U, window=rolling_window)
        rolling_gap = np.abs(rolling - (1.0 - alpha_main))
        rolling_gap = rolling_gap[np.isfinite(rolling_gap)]
        if r.calibrated_pit is None:
            pit_d = np.nan
        elif pit_metric == "ks":
            pit_d = metrics.pit_ks_distance(r.calibrated_pit)
        else:
            pit_d = metrics.pit_cvm_distance(r.calibrated_pit)
        rows.append(
            {
                "method": name,
                f"cov_err(alpha={alpha_main})": cov_err,
                "coverage": coverage,
                "mean_width": width["mean"],
                "median_width": width["median"],
                "rolling_mean_abs_gap": float(np.mean(rolling_gap)) if rolling_gap.size else np.nan,
                "rolling_max_abs_gap": float(np.max(rolling_gap)) if rolling_gap.size else np.nan,
                "rolling_last_abs_gap": float(rolling_gap[-1]) if rolling_gap.size else np.nan,
                f"PIT_{pit_metric.upper()}": pit_d,
                "runtime_s": r.runtime_sec,
            }
        )
    return pd.DataFrame(rows).set_index("method").round(4)


def multilevel_coverage_table(
    results: dict[str, MethodResult],
    y: np.ndarray,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        row = {"method": name}
        for alpha in alphas:
            L, U = r.intervals_by_alpha[alpha]
            row[f"err@alpha={alpha}"] = metrics.marginal_coverage_error(y, L, U, alpha)
        row["avg_gap"] = float(np.mean([row[f"err@alpha={a}"] for a in alphas]))
        row["max_gap"] = float(np.max([row[f"err@alpha={a}"] for a in alphas]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("method").round(4)


def results_to_records(dataset: dict, results: dict[str, MethodResult], alphas: Sequence[float]) -> pd.DataFrame:
    y = np.array([s.y for s in dataset["online"]], dtype=float)
    t = np.array([s.t for s in dataset["online"]], dtype=int)
    rows = []
    for name, res in results.items():
        pit_ks = metrics.pit_ks_distance(res.calibrated_pit) if res.calibrated_pit is not None else np.nan
        pit_cvm = metrics.pit_cvm_distance(res.calibrated_pit) if res.calibrated_pit is not None else np.nan
        for alpha in alphas:
            L, U = res.intervals_by_alpha[alpha]
            for i in range(y.size):
                base_center = dataset["online"][i].F_t_inv(0.5)
                rows.append(
                    {
                        "dataset": dataset["meta"]["dataset"],
                        "dataset_label": dataset["meta"]["label"],
                        "time_index": int(t[i]),
                        "method": name,
                        "alpha": float(alpha),
                        "y": float(y[i]),
                        "lower": float(L[i]),
                        "upper": float(U[i]),
                        "covered": float(L[i] <= y[i] <= U[i]),
                        "width": float(U[i] - L[i]),
                        "center_shift": float(0.5 * (L[i] + U[i]) - base_center),
                        "calibrated_pit": float(res.calibrated_pit[i]) if res.calibrated_pit is not None else np.nan,
                        "pit_ks": pit_ks,
                        "pit_cvm": pit_cvm,
                    }
                )
    return pd.DataFrame(rows)


def run_and_save_dataset(
    name: str,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    max_eval: int = 2500,
    model_type: str = "hgb",
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    methods_factory: Callable[[], dict[str, OnlineMethod]] | None = None,
    train_frac: float | None = None,
    warm_frac: float | None = None,
    eval_start_frac: float | None = None,
    rolling_window: int | None = None,
) -> dict:
    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(
        name,
        data_dir=data_dir,
        max_eval=max_eval,
        model_type=model_type,
        train_frac=train_frac,
        warm_frac=warm_frac,
        eval_start_frac=eval_start_frac,
    )
    results = run_comparison(ds, alphas=alphas, methods_factory=methods_factory)
    y_online = np.array([s.y for s in ds["online"]], dtype=float)
    summary = summary_table(results, y_online, alpha_main=0.10, rolling_window=rolling_window)
    multi = multilevel_coverage_table(results, y_online, alphas=alphas)
    records = results_to_records(ds, results, alphas)
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    multi.reset_index().to_csv(out / "multilevel_coverage.csv", index=False)
    records.to_csv(out / "records.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(ds["meta"], indent=2), encoding="utf-8")
    return {"dataset": ds, "results": results, "summary": summary, "multi": multi, "records": records, "out": out}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["metro_traffic", "beijing_pm25", "jena_climate", "phoenix_weather"])
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--max-eval", type=int, default=2500)
    parser.add_argument("--model-type", choices=["hgb", "ridge"], default="hgb")
    parser.add_argument("--train-frac", type=float, default=None)
    parser.add_argument("--warm-frac", type=float, default=None)
    parser.add_argument("--eval-start-frac", type=float, default=None)
    parser.add_argument("--rolling-window", type=int, default=None)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    for name in args.datasets:
        print(f"Running {name} ...", flush=True)
        run = run_and_save_dataset(
            name,
            out_dir=out,
            data_dir=args.data_dir,
            max_eval=args.max_eval,
            model_type=args.model_type,
            train_frac=args.train_frac,
            warm_frac=args.warm_frac,
            eval_start_frac=args.eval_start_frac,
            rolling_window=args.rolling_window,
        )
        summary = run["summary"].reset_index()
        summary.insert(0, "dataset", name)
        all_summaries.append(summary)
        print(summary.to_string(index=False), flush=True)
    if all_summaries:
        pd.concat(all_summaries, ignore_index=True).to_csv(out / "all_summary.csv", index=False)


if __name__ == "__main__":
    main()
