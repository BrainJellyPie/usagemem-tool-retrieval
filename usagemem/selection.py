"""Model selection on requests held out from the usage log."""

import itertools

import numpy as np

from .metrics import per_query_metrics, selection_score, top_k
from .model import UsageMem, neighbor_gram, solve_ridge, tool_readout

KERNEL_GRID = {"a": (0.3, 0.5, 0.7, 1.0), "gamma": (2.0, 3.0, 5.0), "lam": (0.03, 0.1, 0.3)}
FUSION_GRID = (0.0, 0.1, 0.2, 0.35, 0.5, 1.0, 1.5)


def _kernel_configs(grid, has_dense):
    if not has_dense:
        return [(0.0, 1.0)]
    return list(itertools.product(grid["a"], grid["gamma"]))


def select_kernel(model, texts, dense, gold, grid=KERNEL_GRID, chunk=500, log=print):
    """Choose (a, gamma, lam) by the tool read-out on held-out requests."""
    q = model.encoder.transform(texts)
    has_dense = dense is not None and model.memory.dense is not None
    best, best_score = None, -np.inf
    for a, gamma in _kernel_configs(grid, has_dense):
        tool = {lam: [] for lam in grid["lam"]}
        for s in range(0, len(texts), chunk):
            e = min(len(texts), s + chunk)
            k_all = np.zeros((e - s, len(model.memory)), dtype=np.float32)
            if a < 1:
                k_all += (1.0 - a) * (q[s:e] @ model.memory.sparse.T).toarray()
            if a > 0:
                k_all += a * np.exp(gamma * (dense[s:e] @ model.memory.dense.T - 1.0))
            nb = top_k(k_all, min(model.n_neighbors, len(model.memory)))
            kv = np.take_along_axis(k_all, nb, axis=1)
            gram = neighbor_gram(nb, model.memory, a, gamma)
            for lam in grid["lam"]:
                tool[lam].append(tool_readout(nb, solve_ridge(gram, kv, lam), model.memory))
        for lam in grid["lam"]:
            score = selection_score(per_query_metrics(np.concatenate(tool[lam]), gold))
            log(f"  kernel a={a:g} gamma={gamma:g} lam={lam:g}: {score:.2f}")
            if score > best_score:
                best, best_score = (a, gamma, lam), score
    return best, best_score


def select_weights(readouts, gold, names, grid=FUSION_GRID, passes=2):
    """Coordinate ascent over fusion weights; the tool read-out keeps weight 1."""
    weights = {"tool": 1.0, **{n: 0.0 for n in names}}

    def score(w):
        return selection_score(per_query_metrics(UsageMem.fuse(readouts, w), gold))

    best = score(weights)
    for _ in range(passes):
        for name in names:
            for v in grid:
                trial = dict(weights, **{name: v})
                s = score(trial)
                if s > best + 1e-9:
                    best, weights = s, trial
    return weights, best


def select_usagemem(bench, embeddings=None, grid=KERNEL_GRID, readouts=("set", "clause", "doc_sparse", "doc_dense"),
                    log=print):
    """Select all settings of UsageMem on held-out requests and return them.

    ``embeddings`` is a dict with dense rows for 'train', 'test' and 'tools', or
    None for the TF-IDF-only variant.
    """
    mem, hold = bench.memory_idx, bench.holdout_idx
    texts = bench.train_texts
    mem_dense = None if embeddings is None else embeddings["train"][mem]
    hold_dense = None if embeddings is None else embeddings["train"][hold]
    tool_dense = None if embeddings is None else embeddings["tools"]
    gold = [bench.train_sets[i] for i in hold]

    model = UsageMem(a=0.5 if embeddings is not None else 0.0)
    model.fit([texts[i] for i in mem], [bench.train_sets[i] for i in mem], bench.tool_texts,
              mem_dense, tool_dense, build_clauses="clause" in readouts)
    (a, gamma, lam), _ = select_kernel(model, [texts[i] for i in hold], hold_dense, gold, grid, log=log)
    model.a, model.gamma, model.lam = a, gamma, lam

    names = [n for n in readouts if n != "doc_dense" or embeddings is not None]
    r, _ = model.readouts([texts[i] for i in hold], hold_dense, which=("tool",) + tuple(names))
    weights, score = select_weights(r, gold, names)
    log(f"  fusion weights {weights}: {score:.2f}")
    return {"a": a, "gamma": gamma, "lam": lam, "weights": weights}

