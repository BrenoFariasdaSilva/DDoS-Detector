"""Estimate heterogeneity only from explicitly supported independent effects."""

from collections.abc import Callable
from math import exp, fsum, isfinite, log, sqrt

from scipy.optimize import brentq
from scipy.stats import chi2, t

from ..effects import Record


def _moments(y: list[float], v: list[float], tau: float) -> tuple[float, float, float]:
    """Return the weighted mean, total precision and residual sum of squares."""
    weights = [1 / (value + tau) for value in v]
    total = fsum(weights)
    pivot = y[weights.index(max(weights))]
    center = pivot + fsum(w * (value - pivot) for w, value in zip(weights, y, strict=True)) / total
    q = fsum(w * (value - center) ** 2 for w, value in zip(weights, y, strict=True))
    return center, total, q


def _profile(q: Callable[[float], float], target: float) -> float:
    """Invert decreasing generalized Q on the nonnegative variance scale."""
    if q(0) <= target:
        return 0.0
    high = 1.0
    while q(high) > target:
        high *= 2
        if high > 1e24:
            raise ArithmeticError("Unbounded Q profile")
    return float(brentq(lambda x: q(x) - target, 0, high, xtol=1e-60, rtol=1e-12, maxiter=256))


def _reml(y: list[float], v: list[float]) -> float:
    """Compare the zero boundary and interior restricted likelihood minima."""

    def loss(tau: float) -> float:
        _, precision, q = _moments(y, v, tau)
        return fsum(log(value + tau) for value in v) + log(precision) + q

    # The residual range bounds any stationary variance in the intercept-only model.
    upper = (max(y) - min(y)) ** 2 * len(y)
    if upper == 0:
        return 0.0
    lo = log(min(min(v), upper)) - 24
    hi = log(upper)

    def derivative(tau: float) -> float:
        center, total, _ = _moments(y, v, tau)
        weights = [1 / (value + tau) for value in v]
        return fsum(w * ((total - w) / total - w * (value - center) ** 2) for w, value in zip(weights, y, strict=True))

    grid = [0.0] + [exp(lo + i * (hi - lo) / 256) for i in range(257)]
    scores = [derivative(x) for x in grid]
    candidates = [0.0]
    for i in range(1, len(grid)):
        if scores[i - 1] < 0 <= scores[i]:
            candidates.append(float(brentq(derivative, grid[i - 1], grid[i], xtol=1e-60, rtol=1e-12, maxiter=256)))
    if scores[0] < 0 and len(candidates) == 1:
        raise ArithmeticError("No restricted likelihood optimum")
    return min(candidates, key=loss)


def estimate(y: list[float], v: list[float], config: Record) -> Record:
    """Use modified Knapp-Hartung uncertainty and a conditional prediction interval."""
    k = len(y)
    if k < max(5, config["minimum_independent_sources"]) or k != len(v):
        return dict(status="insufficient_independent_sources")
    if not all(isfinite(x) and abs(x) <= 1 for x in y) or not all(isfinite(x) and 1e-30 <= x <= 1 for x in v):
        return dict(status="unsupported_numeric_range")
    df = k - 1
    confidence = config["confidence_level"]
    tail = (1 - confidence) / 2

    def residual(tau: float) -> float:
        return _moments(y, v, tau)[2] if max(y) != min(y) else 0.0

    q = residual(0)
    try:
        tau = _reml(y, v) if config["estimator"] == "reml" else _profile(residual, df)
        lower = _profile(residual, float(chi2.isf(tail, df)))
        upper = _profile(residual, float(chi2.ppf(tail, df)))
    except (ArithmeticError, ValueError, RuntimeError):
        return dict(status="estimator_failed")
    center, precision, weighted_q = _moments(y, v, tau)
    se = sqrt(max(1.0, weighted_q / df) / precision)
    half = float(t.isf(tail, df)) * se
    prediction = None
    if config["prediction_interval"] and tau > 0:
        width = float(t.isf(tail, df - 1)) * sqrt(tau + se**2)
        prediction = [center - width, center + width]
    return dict(
        status="estimated",
        q=q,
        df=df,
        q_p=float(chi2.sf(q, df)),
        i_squared_percent=100 * max(0.0, 1 - df / q) if q else None,
        tau_squared=tau,
        tau_squared_interval=[lower, upper] if upper else None,
        confidence=confidence,
        estimator=config["estimator"],
        estimate=center,
        standard_error=se,
        interval=[center - half, center + half],
        prediction_interval=prediction,
    )
