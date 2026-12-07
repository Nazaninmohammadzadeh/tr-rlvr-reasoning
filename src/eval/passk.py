"""Unbiased pass@k estimator (Chen et al. 2021, "Evaluating Large Language
Models Trained on Code", Eq. 1): 1 - C(n-c, k) / C(n, k)."""

import math


def pass_at_k(n: int, c: int, k: int) -> float:
    """n samples per question, c of them correct."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    # C(n-c, k) / C(n, k) = prod_{i=0}^{k-1} (n-c-i) / (n-i), numerically stable
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))
