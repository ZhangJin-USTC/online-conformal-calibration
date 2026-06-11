"""
methods.py — implementations of OCC and competing baselines.

Methods covered:
    OCC                    — Online Conformal Calibration (this paper)
    StaticPIT              — fit isotonic once on warmup, never update (baseline
                             already in the OCC paper)
    RollingIDR             — Henzi--Ziegel--Gneiting (2021), isotonic distributional
                             regression on a rolling window of size K
    DCP                    — Chernozhukov--Wutrich--Zhu (2021), Distributional
                             Conformal Prediction: empirical PIT quantile from a
                             rolling window (no isotonic step)
    WeightedDCP            — DCP with geometric forgetting weights (ablation: OCC
                             without the isotonic+binning step)
    ACI                    — Gibbs--Candes (2021), Adaptive Conformal Inference:
                             online quantile-level adaptation

Each method exposes the OnlineMethod interface from core.py. See README.md for
which methods support which evaluation mode.

References (add to bibliography if you cite a method):
  • Henzi, A., Ziegel, J. F., & Gneiting, T. (2021). Isotonic distributional
    regression. JRSSB.
  • Chernozhukov, V., Wuthrich, K., & Zhu, Y. (2021). Distributional conformal
    prediction. PNAS.
  • Gibbs, I., & Candes, E. (2021). Adaptive conformal inference under
    distribution shift. NeurIPS.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
from typing import Callable, Optional, Sequence
import math
import numpy as np
from scipy.stats import ks_2samp

from core import OnlineMethod, Step, isotonic_fit_predict


Q_GRID = np.linspace(0.001, 0.999, 401)


def load_aci_baselines(path: str | Path | None = None):
    """Load the scalar adaptive conformal baselines used in earlier runs."""
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    candidates.append(Path(__file__).resolve().with_name("ACI_new_baselines.py"))
    for candidate in candidates:
        if candidate.exists():
            spec = importlib.util.spec_from_file_location("aci_new_baselines_external", candidate)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError("Could not find ACI_new_baselines.py.")


# =============================================================================
# OCC (Online Conformal Calibration) — the paper's method
# =============================================================================


class BaseCDF(OnlineMethod):
    """Uncalibrated base predictive distribution."""

    def update(self, step: Step) -> None:
        pass

    def predict_g(self, u_grid: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(u_grid, dtype=float), 0.0, 1.0)


class ScalarAdaptiveCP(OnlineMethod):
    """Adapter for interval-only adaptive conformal baselines.

    The older ACI-family baselines consume a predictive quantile grid ``(qs,
    qv)`` and expose ``interval(qs, qv)`` / ``observe(...)``. This adapter lets
    them run inside the Step/F_t_inv framework. They do not produce a PIT
    recalibration map, so PIT metrics remain undefined for these methods.
    """

    interval_only = True

    def __init__(
        self,
        method_cls,
        display_name: str,
        alpha_target: float = 0.10,
        kwargs: dict | None = None,
        q_grid: np.ndarray | None = None,
    ) -> None:
        self.method_cls = method_cls
        self.display_name = display_name
        self.alpha_target = float(alpha_target)
        self.kwargs = dict(kwargs or {})
        self.q_grid = np.asarray(Q_GRID if q_grid is None else q_grid, dtype=float)
        self.model = self.method_cls(alpha_target=self.alpha_target, **self.kwargs)
        self._last_interval: tuple[float, float] | None = None
        self._last_qv: np.ndarray | None = None

    def set_alpha_target(self, alpha: float) -> None:
        self.alpha_target = float(alpha)
        self.model = self.method_cls(alpha_target=self.alpha_target, **self.kwargs)
        self._last_interval = None
        self._last_qv = None

    def _quantile_values(self, F_t_inv: Callable[[float], float]) -> np.ndarray:
        return np.asarray(F_t_inv(self.q_grid), dtype=float)

    def predict_interval(
        self,
        F_t_inv: Callable[[float], float],
        alpha: float,
        eps: float = 1e-4,
    ) -> tuple[float, float]:
        if abs(float(alpha) - self.alpha_target) > 1e-12:
            raise ValueError(
                f"{self.display_name} was configured for alpha_target={self.alpha_target} "
                f"but called with alpha={alpha}."
            )
        qv = self._quantile_values(F_t_inv)
        L, U = self.model.interval(self.q_grid, qv)
        self._last_interval = (float(L), float(U))
        self._last_qv = qv
        return self._last_interval

    def update(self, step: Step) -> None:
        if self._last_interval is None or self._last_qv is None or step.y is None:
            return
        L, U = self._last_interval
        self.model.observe(float(step.y), L, U, self.q_grid, self._last_qv)

    def predict_g(self, u_grid: np.ndarray) -> np.ndarray:
        raise NotImplementedError(f"{self.display_name} is an interval-only method.")

    @property
    def name(self) -> str:
        return self.display_name


def scalar_adaptive_methods(
    alpha_target: float = 0.10,
    baseline_path: str | Path | None = None,
    include_aci: bool = False,
) -> dict[str, OnlineMethod]:
    """Return scalar adaptive conformal baselines wrapped as OnlineMethod."""
    baselines = load_aci_baselines(baseline_path)
    gammas = (0.002, 0.004, 0.008, 0.016, 0.032, 0.064)
    methods: dict[str, OnlineMethod] = {}
    if include_aci:
        methods["ACI-External"] = ScalarAdaptiveCP(
            baselines.ACI,
            "ACI-External",
            alpha_target=alpha_target,
            kwargs={"gamma": 0.02},
        )
    methods.update(
        {
            "DtACI": ScalarAdaptiveCP(
                baselines.DtACI,
                "DtACI",
                alpha_target=alpha_target,
                kwargs={"gammas": gammas},
            ),
            "SF-OGD": ScalarAdaptiveCP(
                baselines.SFOGD,
                "SF-OGD",
                alpha_target=alpha_target,
                kwargs={"gamma": 0.08},
            ),
            "SAOCP": ScalarAdaptiveCP(
                baselines.SAOCP,
                "SAOCP",
                alpha_target=alpha_target,
            ),
            "AgACI": ScalarAdaptiveCP(
                baselines.AgACI,
                "AgACI",
                alpha_target=alpha_target,
                kwargs={"gammas": gammas, "eta": 0.15},
            ),
        }
    )
    return methods


class OCC(OnlineMethod):
    """Online Conformal Calibration with geometric forgetting + bin-isotonic.

    Two memory regimes:
      • fixed lambda (use ``lam=0.99`` etc.)
      • adaptive lambda from a split-window KS statistic (set
        ``adaptive=True``, configure ``D_window`` and ``phi`` per the paper)

    This implementation follows the manuscript experiments: it maintains
    exponentially-forgotten bin sufficient statistics and fits a weighted PAV
    map over bin centers. The adaptive version chooses lambda from a recent
    split-window KS statistic; large recent drift makes lambda smaller.
    """

    def __init__(
        self,
        lam: float = 0.995,
        c_B: float = 1.0,
        bins: int | None = 70,
        adaptive: bool = False,
        lam_min: float = 0.90,
        lam_max: float = 0.997,
        beta: float = 35.0,
        tau: float = 0.18,
        window: int = 120,
        max_history: int = 3000,
        max_buffer: int = 100_000,
    ):
        self.lam = lam
        self.c_B = c_B
        self.bins = bins
        self.adaptive = adaptive
        self.lam_min = lam_min
        self.lam_max = lam_max
        self.beta = beta
        self.tau = tau
        self.window = window
        self.max_history = max_history
        self.max_buffer = max_buffer
        self._U: deque[float] = deque(maxlen=max_history)
        self._t = 0
        self._g_cache: Callable[[np.ndarray], np.ndarray] | None = None
        B = self.B
        self._centers = (np.arange(B) + 0.5) / B
        self._w = np.zeros(B, dtype=float)
        self._s = np.zeros(B, dtype=float)
        self.lambda_path: list[float] = []

    @property
    def n_eff(self) -> float:
        lam = self.lam_max if self.adaptive else self.lam
        return 1.0 / max(1e-6, 1.0 - lam)

    @property
    def B(self) -> int:
        if self.bins is not None:
            return max(4, int(self.bins))
        return max(4, int(round(self.c_B * self.n_eff ** (1.0 / 3.0))))

    def _lambda(self, u: float) -> float:
        if not self.adaptive:
            return float(self.lam)
        vals = np.asarray(list(self._U) + [u], dtype=float)
        vals = vals[-self.window :]
        if vals.size < self.window:
            return float(self.lam_max)
        half = self.window // 2
        d = float(ks_2samp(vals[:half], vals[half:], method="asymp").statistic)
        lam = self.lam_min + (self.lam_max - self.lam_min) / (
            1.0 + math.exp(self.beta * (d - self.tau))
        )
        return float(np.clip(lam, self.lam_min, self.lam_max))

    def _rank(self, u: float, lam: float) -> float:
        if not self._U:
            return float(u)
        hist = np.asarray(self._U, dtype=float)
        age = np.arange(hist.size - 1, -1, -1, dtype=float)
        weights = lam**age
        return float(np.sum(weights * (hist <= u)) / np.sum(weights))

    def _refit(self) -> None:
        """Rebuild the calibration map from current sufficient statistics."""
        if np.sum(self._w > 1e-10) < 2:
            self._g_cache = lambda u: np.clip(np.atleast_1d(u), 0.0, 1.0)
            return

        raw = self._centers.copy()
        seen = self._w > 1e-10
        raw[seen] = self._s[seen] / self._w[seen]

        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        # A small floor keeps empty bins from creating arbitrary jumps while
        # letting observed bins dominate the fit.
        iso.fit(self._centers, raw, sample_weight=self._w + 1e-6)
        fitted = iso.predict(self._centers)
        knots_x = np.concatenate([[0.0], self._centers, [1.0]])
        knots_y = np.concatenate([[0.0], fitted, [1.0]])
        knots_y = np.maximum.accumulate(knots_y)  # guarantee monotone

        def g(u_grid, _kx=knots_x, _ky=knots_y):
            u_arr = np.atleast_1d(u_grid)
            return np.interp(u_arr, _kx, _ky)

        self._g_cache = g

    def update(self, step: Step) -> None:
        u = float(np.clip(step.u, 1e-6, 1.0 - 1e-6))
        lam = self._lambda(u)
        v = self._rank(u, lam)
        self._w *= lam
        self._s *= lam
        b = min(self.B - 1, int(u * self.B))
        self._w[b] += 1.0
        self._s[b] += v
        self._U.append(u)
        self._t = step.t
        self.lambda_path.append(lam)
        self._g_cache = None  # invalidate cache; refit on next predict

    def predict_g(self, u_grid: np.ndarray) -> np.ndarray:
        if self._g_cache is None:
            self._refit()
        return self._g_cache(u_grid)


# =============================================================================
# Static-PIT baseline (fit isotonic once on warmup, never update)
# =============================================================================


class StaticPIT(OnlineMethod):
    """Fit isotonic on the warmup PIT values; never update afterwards.

    This is the simplest baseline already present in the OCC paper.
    """

    def __init__(self) -> None:
        self._g: Callable[[np.ndarray], np.ndarray] | None = None
        self._frozen = False

    def warmup(self, warmup_steps: Sequence[Step]) -> None:
        if not warmup_steps:
            self._g = lambda u: np.clip(u, 0.0, 1.0)
            self._frozen = True
            return
        U = np.array([s.u for s in warmup_steps])
        # rank target = empirical CDF
        order = np.argsort(U)
        ranks = np.empty(len(U))
        ranks[order] = (np.arange(len(U)) + 1) / len(U)
        self._g = isotonic_fit_predict(U, ranks)
        self._frozen = True

    def update(self, step: Step) -> None:
        # by design: do nothing
        pass

    def predict_g(self, u_grid: np.ndarray) -> np.ndarray:
        if self._g is None:
            return np.clip(u_grid, 0.0, 1.0)
        return self._g(u_grid)


# =============================================================================
# Rolling-IDR (Henzi--Ziegel--Gneiting 2021), rolling-window isotonic
# =============================================================================


class RollingIDR(OnlineMethod):
    """Isotonic distributional regression on a rolling window of size K."""

    def __init__(self, K: int = 500):
        self.K = K
        self._U: deque[float] = deque(maxlen=K)
        self._g_cache: Callable[[np.ndarray], np.ndarray] | None = None

    def update(self, step: Step) -> None:
        self._U.append(float(step.u))
        self._g_cache = None

    def _refit(self) -> None:
        if len(self._U) < 4:
            self._g_cache = lambda u: np.clip(u, 0.0, 1.0)
            return
        U = np.asarray(self._U)
        order = np.argsort(U)
        ranks = np.empty(len(U))
        ranks[order] = (np.arange(len(U)) + 1) / len(U)
        self._g_cache = isotonic_fit_predict(U, ranks)

    def predict_g(self, u_grid: np.ndarray) -> np.ndarray:
        if self._g_cache is None:
            self._refit()
        return self._g_cache(u_grid)


# =============================================================================
# DCP (Chernozhukov--Wutrich--Zhu 2021), empirical PIT quantile
# =============================================================================


class DCP(OnlineMethod):
    """Distributional Conformal Prediction.

    PIT-based formulation: at time t, with window of past PIT values
    ``{u_{t-K}, ..., u_{t-1}}``, the (1-alpha) interval uses the empirical
    alpha/2 and 1-alpha/2 quantiles of the past PIT distribution as the
    calibrated PIT bounds.

    Equivalently, hat_g_t = empirical CDF of past PIT values (no isotonic
    smoothing or binning).
    """

    def __init__(self, K: int = 500):
        self.K = K
        self._U: deque[float] = deque(maxlen=K)
        self._g_cache: Callable[[np.ndarray], np.ndarray] | None = None

    def update(self, step: Step) -> None:
        self._U.append(float(step.u))
        self._g_cache = None

    def _refit(self) -> None:
        if len(self._U) == 0:
            self._g_cache = lambda u: np.clip(u, 0.0, 1.0)
            return
        sorted_U = np.sort(np.asarray(self._U))
        n = len(sorted_U)

        def g(u_grid):
            u_arr = np.atleast_1d(u_grid)
            return np.searchsorted(sorted_U, u_arr, side="right") / n

        self._g_cache = g

    def predict_g(self, u_grid: np.ndarray) -> np.ndarray:
        if self._g_cache is None:
            self._refit()
        return self._g_cache(u_grid)


# =============================================================================
# Weighted DCP (ablation: OCC without binning / isotonic)
# =============================================================================


class WeightedDCP(OnlineMethod):
    """DCP with geometric forgetting weights but no isotonic / binning step.

    Useful as an ablation isolating what OCC's binning + isotonic adds beyond a
    pure weighted-ECDF.
    """

    def __init__(self, lam: float = 0.995, max_buffer: int = 100_000):
        self.lam = lam
        self._U: deque[float] = deque(maxlen=max_buffer)
        self._g_cache: Callable[[np.ndarray], np.ndarray] | None = None

    def update(self, step: Step) -> None:
        self._U.append(float(step.u))
        self._g_cache = None

    def _refit(self) -> None:
        if len(self._U) == 0:
            self._g_cache = lambda u: np.clip(u, 0.0, 1.0)
            return
        U = np.asarray(self._U)
        T = len(U)
        weights = self.lam ** np.arange(T - 1, -1, -1)
        W = weights.sum()
        order = np.argsort(U)
        U_sorted = U[order]
        w_sorted = weights[order]
        cum_w = np.cumsum(w_sorted) / W

        def g(u_grid):
            u_arr = np.atleast_1d(u_grid)
            idx = np.searchsorted(U_sorted, u_arr, side="right")
            out = np.where(idx > 0, cum_w[np.clip(idx - 1, 0, T - 1)], 0.0)
            return np.clip(out, 0.0, 1.0)

        self._g_cache = g

    def predict_g(self, u_grid: np.ndarray) -> np.ndarray:
        if self._g_cache is None:
            self._refit()
        return self._g_cache(u_grid)


# =============================================================================
# ACI (Gibbs--Candes 2021), Adaptive Conformal Inference
# =============================================================================


class ACI(OnlineMethod):
    """Online quantile-level adaptation.

    State: a single scalar ``alpha_t`` ∈ (0,1). Update rule on observing
    miscoverage err_t ∈ {0, 1}:
        alpha_{t+1} = alpha_t + gamma * (alpha - err_t).
    Targets long-run miscoverage equal to alpha.

    ACI does not natively produce a recalibration map hat_g_t. We provide
    ``predict_interval`` directly. ``predict_g`` is not implemented.
    """

    def __init__(self, alpha_target: float = 0.1, gamma: float = 0.005):
        self.alpha_target = alpha_target
        self.gamma = gamma
        self.alpha_t = alpha_target
        self._last_interval: tuple[float, float] | None = None

    def predict_interval(
        self,
        F_t_inv: Callable[[float], float],
        alpha: float,
        eps: float = 1e-4,
    ) -> tuple[float, float]:
        # ACI ignores the ``alpha`` argument because it adapts its own
        # internal alpha_t to hit the target self.alpha_target. We could allow
        # multiple parallel ACI instances per target; for the comparison,
        # instantiate one ACI per target alpha.
        if alpha != self.alpha_target:
            raise ValueError(
                f"ACI was configured for alpha_target={self.alpha_target} "
                f"but called with alpha={alpha}. Instantiate one ACI per target."
            )
        a = float(np.clip(self.alpha_t, eps, 1.0 - eps))
        L, U = F_t_inv(a / 2.0), F_t_inv(1.0 - a / 2.0)
        self._last_interval = (L, U)
        return L, U

    def update(self, step: Step) -> None:
        if self._last_interval is None or step.y is None:
            return
        L, U = self._last_interval
        err_t = 1.0 if (step.y < L or step.y > U) else 0.0
        self.alpha_t = float(
            np.clip(self.alpha_t + self.gamma * (self.alpha_target - err_t), 1e-4, 0.5)
        )

    def predict_g(self, u_grid: np.ndarray) -> np.ndarray:
        raise NotImplementedError("ACI is an interval-only method.")
