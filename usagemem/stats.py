"""Paired bootstrap over test requests."""

import numpy as np


def paired_bootstrap(a, b, n_resamples=10000, seed=0):
    """Mean difference a - b with a 95% interval and a one-sided p-value."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    means = np.empty(n_resamples)
    for s in range(0, n_resamples, 1000):
        idx = rng.integers(0, len(d), (min(1000, n_resamples - s), len(d)))
        means[s:s + len(idx)] = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "low": float(np.percentile(means, 2.5)),
            "high": float(np.percentile(means, 97.5)), "p": float((means <= 0).mean())}
