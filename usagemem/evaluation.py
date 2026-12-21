"""Helpers shared by the scripts: data views, model building and result tables."""

import json
import os

import numpy as np

from .metrics import METRICS, mean_metrics
from .model import UsageMem


def view(bench, part, embeddings=None):
    """Texts, tool sets and dense rows of one part of a benchmark.

    ``part`` is 'memory' (log entries used during selection), 'holdout'
    (requests held out from the log), 'train' (the whole log) or 'test'.
    """
    if part == "test":
        dense = None if embeddings is None else embeddings["test"]
        return list(bench.test_texts), list(bench.test_sets), dense
    if part == "train":
        dense = None if embeddings is None else embeddings["train"]
        return list(bench.train_texts), list(bench.train_sets), dense
    idx = {"memory": bench.memory_idx, "holdout": bench.holdout_idx}[part]
    dense = None if embeddings is None else embeddings["train"][idx]
    return [bench.train_texts[i] for i in idx], [bench.train_sets[i] for i in idx], dense


def fit_usagemem(bench, settings, embeddings=None, log_part="train", build_clauses=None, **kw):
    """UsageMem with the given settings and ``log_part`` of the log as memory."""
    texts, sets, dense = view(bench, log_part, embeddings)
    model = UsageMem(a=settings["a"], gamma=settings["gamma"], lam=settings["lam"],
                     weights=dict(settings["weights"]), **kw)
    if build_clauses is None:
        build_clauses = settings["weights"].get("clause", 0) != 0
    return model.fit(texts, sets, bench.tool_texts, dense,
                     None if embeddings is None else embeddings["tools"], build_clauses=build_clauses)


def sample_indices(n, size, seed=0):
    """A fixed random sample of ``size`` indices out of ``n`` (all indices if size is None)."""
    if size is None or size >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size, replace=False))


def print_table(rows, metrics=METRICS):
    """Print a table of mean metrics, one row per method."""
    width = max(len(name) for name in rows) + 2
    print("".ljust(width) + "".join(m.rjust(8) for m in metrics))
    for name, res in rows.items():
        print(name.ljust(width) + "".join(f"{res[m]:8.2f}" for m in metrics))


def summarize(per_query, mask=None):
    if mask is not None:
        per_query = {m: v[mask] for m, v in per_query.items()}
    return mean_metrics(per_query)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def candidates_and_examples(bench, settings, embeddings, log_part, query_part, n_candidates=20, n_examples=5):
    """UsageMem candidates, confidence P* and the nearest logged requests with their tools."""
    from .baselines import nearest_logged

    model = fit_usagemem(bench, settings, embeddings, log_part=log_part)
    texts, sets, dense = view(bench, query_part, embeddings)
    top, conf = model.score(texts, dense, top=n_candidates)
    nb, _ = nearest_logged(model.encoder.transform(texts), dense, model.memory,
                           settings["a"], settings["gamma"], n_examples)
    log_texts, log_sets, _ = view(bench, log_part, embeddings)
    examples = [[(log_texts[j], log_sets[j]) for j in row] for row in nb]
    return {"texts": texts, "sets": sets, "dense": dense, "top": top, "conf": conf, "examples": examples}
