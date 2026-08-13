from __future__ import annotations

import math
from typing import Callable, Iterable

import numpy as np


def normalize_direction(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def effective_ranks(eigenvalues: np.ndarray, floor: float = 1e-12) -> dict[str, float]:
    values = np.maximum(np.asarray(eigenvalues, dtype=np.float64), 0.0)
    total = float(values.sum())
    if total <= floor:
        return {"participation_ratio": 0.0, "entropy": 0.0}
    pr = total * total / max(float(np.square(values).sum()), floor)
    p = values / total
    p = p[p > 0]
    entropy = float(np.exp(-(p * np.log(p)).sum()))
    return {"participation_ratio": float(pr), "entropy": entropy}


def explained_variance_dimensions(eigenvalues: np.ndarray) -> dict[str, int]:
    values = np.maximum(np.asarray(eigenvalues, dtype=np.float64), 0.0)
    total = float(values.sum())
    if total == 0:
        return {f"pc_{int(t * 100)}": 0 for t in (0.50, 0.80, 0.90, 0.95, 0.99)}
    cumulative = np.cumsum(values) / total
    return {
        f"pc_{int(threshold * 100)}": int(np.searchsorted(cumulative, threshold) + 1)
        for threshold in (0.50, 0.80, 0.90, 0.95, 0.99)
    }


def bootstrap_ci(
    values: Iterable[float], n_bootstrap: int = 2000, seed: int = 42
) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    if array.size == 1:
        return float(array[0]), float(array[0])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_bootstrap, array.size))
    means = array[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_summary(
    differences: Iterable[float], n_bootstrap: int = 2000, seed: int = 42
) -> dict[str, float | int]:
    values = np.asarray(list(differences), dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "n_utterances": 0,
            "mean_difference": float("nan"),
            "median_difference": float("nan"),
            "std_difference": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "win_rate": float("nan"),
            "paired_effect_dz": float("nan"),
            "q90": float("nan"),
            "worst10_mean": float("nan"),
        }
    std = float(values.std(ddof=1)) if values.size > 1 else 0.0
    ci_low, ci_high = bootstrap_ci(values, n_bootstrap=n_bootstrap, seed=seed)
    count = max(1, int(math.ceil(0.1 * values.size)))
    return {
        "n_utterances": int(values.size),
        "mean_difference": float(values.mean()),
        "median_difference": float(np.median(values)),
        "std_difference": std,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "win_rate": float((values > 0).mean()),
        "paired_effect_dz": float(values.mean() / std) if std > 0 else float("nan"),
        "q90": float(np.quantile(values, 0.9)),
        "worst10_mean": float(np.sort(values)[-count:].mean()),
    }


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=np.float64)
    out = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if valid.size == 0:
        return out
    order = valid[np.argsort(p[valid])]
    adjusted = np.maximum.accumulate(
        np.asarray([(len(order) - rank) * p[idx] for rank, idx in enumerate(order)])
    )
    out[order] = np.minimum(adjusted, 1.0)
    return out


def bootstrap_utterances(
    items: list,
    statistic: Callable[[list], float],
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    if not items:
        return float("nan"), float("nan")
    if len(items) == 1:
        value = float(statistic(items))
        return value, value
    rng = np.random.default_rng(seed)
    values = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        draw = rng.integers(0, len(items), size=len(items))
        values[index] = statistic([items[i] for i in draw])
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))
