"""Retrieval metrics: Recall@K, NDCG@K and COMP@K (all in percent)."""

import numpy as np

METRICS = ("R@3", "R@5", "N@3", "N@5", "C@3", "C@5")


def top_k(scores, k):
    """Indices of the ``k`` highest scores per row, in descending order."""
    scores = np.asarray(scores)
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def ranking_metrics(ranking, gold_sets, ks=(3, 5)):
    """Per-request metrics from ranked tool indices of shape (requests, >= max(ks))."""
    kmax = max(ks)
    discount = 1.0 / np.log2(np.arange(2, kmax + 2))
    out = {f"{m}@{k}": np.zeros(len(gold_sets)) for m in ("R", "N", "C") for k in ks}
    for i, gold in enumerate(gold_sets):
        g = set(gold)
        hit = np.array([t in g for t in ranking[i, :kmax]], dtype=float)
        for k in ks:
            n_hit = hit[:k].sum()
            ideal = discount[: min(len(g), k)].sum()
            out[f"R@{k}"][i] = 100.0 * n_hit / len(g)
            out[f"N@{k}"][i] = 100.0 * (hit[:k] * discount[:k]).sum() / ideal
            out[f"C@{k}"][i] = 100.0 * float(n_hit == len(g))
    return {m: out[m] for m in METRICS if m in out}


def per_query_metrics(scores, gold_sets, ks=(3, 5)):
    """Per-request metrics for a score matrix of shape (requests, tools)."""
    return ranking_metrics(top_k(scores, max(ks)), gold_sets, ks)


def mean_metrics(per_query):
    return {m: float(np.mean(v)) for m, v in per_query.items()}


def selection_score(per_query):
    """Average of all metrics, used to compare settings on held-out requests."""
    return float(np.mean([np.mean(v) for v in per_query.values()]))
