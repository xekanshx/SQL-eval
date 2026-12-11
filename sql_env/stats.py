"""Small, dependency-free statistics for comparing models on the same tasks.

Eval sets here are small (60-1034 items), so a point accuracy alone can be
misleading: a 3-point gap on 60 questions is two questions. Every headline
number in the report therefore carries a bootstrap CI, and every
"model A vs model B" claim carries a paired significance test, because both
models answer the *same* questions (paired data -> McNemar, not two
independent proportions).
"""
from __future__ import annotations

import math
import random
from typing import Sequence


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(xs: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of ``xs``."""
    if not xs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(mean([xs[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(int((1 - alpha / 2) * n_boot), n_boot - 1)]
    return (lo, hi)


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Mean of (b - a) with a paired bootstrap CI. ``a`` and ``b`` must be aligned per task."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    diffs = [y - x for x, y in zip(a, b)]
    return mean(diffs), bootstrap_ci(diffs, n_boot=n_boot, alpha=alpha, seed=seed)


def mcnemar_exact(a: Sequence[float], b: Sequence[float]) -> dict:
    """Exact (binomial) McNemar test on paired binary outcomes.

    Only discordant pairs carry information: ``b_only`` = tasks B solved and
    A didn't, ``a_only`` the reverse. Under H0 (no difference) each
    discordant pair is a fair coin flip.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    a_only = sum(1 for x, y in zip(a, b) if x >= 0.5 and y < 0.5)
    b_only = sum(1 for x, y in zip(a, b) if y >= 0.5 and x < 0.5)
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return {"a_only": a_only, "b_only": b_only, "p_value": min(1.0, 2 * tail)}


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021): probability that at
    least one of k samples drawn without replacement from n (c correct) is correct.
    """
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))
