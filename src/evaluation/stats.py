"""Statistics for comparing runs (pure Python, no torch).

A single number per run hides how much of a difference is noise. These helpers give:
  - wilson_ci: a confidence interval for one accuracy (e.g. MMLU, n=150), which stays
    sensible near 0 or 1, unlike the normal approximation.
  - paired_bootstrap: the difference between two runs scored on the SAME examples, with a
    95% interval and a two-sided p-value (Efron and Tibshirani 1993; the standard test in NLP,
    see Dror et al., ACL 2018, "The Hitchhiker's Guide to Testing Statistical Significance in NLP").
  - mcnemar_exact: the exact test for two runs' right/wrong answers on the same questions.
  - holm: Holm-Bonferroni correction when several runs are each compared with one reference.
  - seed_summary: mean and t-interval over repeated seeds (Reimers and Gurevych, EMNLP 2017,
    show single-seed comparisons of neural models are often reversed by another seed).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

Z95 = 1.959963984540054

# Two-sided 97.5% quantiles of Student's t for small degrees of freedom (seed counts).
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def wilson_ci(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Mean of (b - a) over paired items, its 95% percentile interval and a two-sided p-value.

    The p-value is the share of resamples whose difference has the opposite sign of the
    observed one (doubled and capped at 1), i.e. the paired bootstrap test.
    """
    if len(a) != len(b):
        raise ValueError(f"paired samples must have the same length ({len(a)} vs {len(b)})")
    if not a:
        raise ValueError("cannot bootstrap an empty sample")
    d = [y - x for x, y in zip(a, b, strict=True)]
    n = len(d)
    obs = sum(d) / n
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]
    if obs > 0:
        p = 2 * sum(m <= 0 for m in means) / n_boot
    elif obs < 0:
        p = 2 * sum(m >= 0 for m in means) / n_boot
    else:
        p = 1.0
    return {"diff": obs, "ci_low": lo, "ci_high": hi, "p_value": min(1.0, p), "n": n}


def mcnemar_exact(a: Sequence[int], b: Sequence[int]) -> dict[str, float]:
    """Exact McNemar test for paired 0/1 outcomes (a = reference run, b = other run)."""
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"only_reference_right": only_a, "only_other_right": only_b, "p_value": p,
            "diff": (only_b - only_a) / len(a) if len(a) else 0.0}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out


def seed_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    """Mean, sample std and 95% t-interval over repeated seeds."""
    n = len(values)
    if n == 0:
        raise ValueError("no values")
    mean = sum(values) / n
    if n == 1:
        return {"mean": mean, "std": None, "ci_low": None, "ci_high": None, "n_seeds": 1}
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    t = _T975.get(n - 1, Z95)
    half = t * std / math.sqrt(n)
    return {"mean": mean, "std": std, "ci_low": mean - half, "ci_high": mean + half, "n_seeds": n}
