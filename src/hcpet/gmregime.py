"""Decision rules of the per-encoding training-regime plan.

docs/superpowers/plans/2026-12-10-per-encoding-training-regime.md §2, fixed before any result
existed. A setting is scored per subject (r vs own gaze on the pipeline's inner-validation
runs, Fisher-z mean over the subject's runs). The noise floor is the spread of per-subject
differences between two training seeds of the same setting.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np

MIN_GAIN = 0.005  # the smallest mean gain in r worth adopting
SE_MULT = 2.0  # ... and it must exceed this many seed-noise standard errors
P_HI_BOUNDS = (1.2e-4, 3e-4)  # the higher peak lr tested in step 2a


class Noise(TypedDict):
    sd: float  # SD over subjects of the per-subject difference between two seeds
    se: float  # sd / sqrt(n)
    n: int


class Verdict(TypedDict):
    n: int
    mean_diff: float
    median_diff: float
    better: int
    threshold: float
    adopt: bool


def pool_folds(per_fold: list[dict[str, float]]) -> dict[str, float]:
    """One score per subject over several folds' inner validations: a subject who
    validates in more than one fold gets the mean of their finite scores."""
    acc: dict[str, list[float]] = {}
    for d in per_fold:
        for s, v in d.items():
            if np.isfinite(v):
                acc.setdefault(s, []).append(float(v))
    return {s: float(np.mean(v)) for s, v in acc.items()}


def _paired(a: dict[str, float], b: dict[str, float]) -> np.ndarray:
    keys = sorted(k for k in a.keys() & b.keys() if np.isfinite(a[k]) and np.isfinite(b[k]))
    return np.array([a[k] - b[k] for k in keys], dtype=float)


def noise_floor(seed_a: dict[str, float], seed_b: dict[str, float]) -> Noise:
    """The seed-to-seed spread of the same setting, per subject."""
    d = _paired(seed_a, seed_b)
    if d.size < 3:
        raise ValueError(f"need at least 3 subjects in both seeds, have {d.size}")
    sd = float(np.std(d, ddof=1))
    return {"sd": sd, "se": sd / float(np.sqrt(d.size)), "n": int(d.size)}


def adopt(cand: dict[str, float], ref: dict[str, float], noise: Noise) -> Verdict:
    """The adoption rule: mean paired gain > SE_MULT x seed SE, >= MIN_GAIN, and more than
    half of the subjects better. Anything less keeps the reference."""
    d = _paired(cand, ref)
    threshold = max(SE_MULT * noise["se"], MIN_GAIN)
    if d.size == 0:
        return {
            "n": 0,
            "mean_diff": float("nan"),
            "median_diff": float("nan"),
            "better": 0,
            "threshold": threshold,
            "adopt": False,
        }
    mean = float(d.mean())
    better = int((d > 0).sum())
    return {
        "n": int(d.size),
        "mean_diff": mean,
        "median_diff": float(np.median(d)),
        "better": better,
        "threshold": threshold,
        "adopt": bool(mean > threshold and better * 2 > d.size),
    }


def pick_length(by_length: dict[float, dict[str, float]], noise: Noise) -> float:
    """The shortest training length (in passes) whose mean score over the subjects every
    length shares is within one seed SE of the best length's."""
    if not by_length:
        raise ValueError("no lengths to choose from")
    common = set.intersection(
        *({k for k, v in d.items() if np.isfinite(v)} for d in by_length.values())
    )
    if not common:
        raise ValueError("the lengths share no scored subject")
    means = {L: float(np.mean([d[k] for k in sorted(common)])) for L, d in by_length.items()}
    top = max(means.values())
    return min(L for L, m in means.items() if m >= top - noise["se"])


def smooth_loss(loss: np.ndarray, beta: float = 0.98) -> np.ndarray:
    """Bias-corrected exponential moving average (the usual lr-finder smoothing)."""
    out = np.empty(len(loss))
    avg = 0.0
    for i, v in enumerate(loss, start=1):
        avg = beta * avg + (1 - beta) * float(v)
        out[i - 1] = avg / (1 - beta**i)
    return out


def peak_from_range(lr: np.ndarray, loss: np.ndarray) -> tuple[float, float]:
    """(L*, P_hi) from an lr range test: L* is the lr at the smoothed loss minimum, ignoring
    the first 10 % of the ramp (the warm-start transient); P_hi = L*/10 clipped to
    P_HI_BOUNDS."""
    lr, loss = np.asarray(lr, float), np.asarray(loss, float)
    ok = np.isfinite(lr) & np.isfinite(loss)
    lr, sm = lr[ok], smooth_loss(loss[ok])
    skip = len(sm) // 10
    i = skip + int(np.argmin(sm[skip:]))
    l_star = float(lr[i])
    return l_star, float(np.clip(l_star / 10, *P_HI_BOUNDS))
