"""UsageMem: a training-free tool retriever that reads the usage log as memory.

For a request q, the M logged requests with the largest kernel values form the
neighborhood N(q). A kernel ridge regression restricted to N(q),

    alpha = (K + lam * I)^{-1} k_q,

weights the neighbors jointly, so near-duplicate neighbors share one weight.
The weights are read in four ways and fused:

    tool      f_t = sum_i alpha_i y_it
    set       P_s = sum_{i: S_i = s} alpha_i,  h_t = max_{s containing t} P_s
    clause    the same regression over a memory of request clauses
    document  sparse and dense cosine between q and each tool document

The support of the strongest logged set, P* = max_s P_s, is a confidence score.
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .metrics import top_k
from .text import SparseEncoder, split_clauses

READOUTS = ("tool", "set", "clause", "doc_sparse", "doc_dense")
DEFAULT_WEIGHTS = {"tool": 1.0, "set": 0.0, "clause": 0.0, "doc_sparse": 0.0, "doc_dense": 0.0}


class Memory:
    """Logged requests with sparse rows, optional dense rows and tool labels."""

    def __init__(self, sparse, dense, labels, set_ids=None, set_members=None):
        self.sparse = sparse.tocsr()
        self.dense = None if dense is None else np.ascontiguousarray(dense, dtype=np.float32)
        self.labels = labels.tocsr()
        self.set_ids = set_ids
        self.set_members = set_members
        if set_ids is not None:
            n = len(set_ids)
            self.set_onehot = sp.csr_matrix((np.ones(n, np.float32), (np.arange(n), set_ids)),
                                            shape=(n, len(set_members)))

    def __len__(self):
        return self.sparse.shape[0]


def label_matrix(sets, n_tools):
    rows = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
    cols = np.concatenate([np.asarray(s, dtype=np.int64) for s in sets]) if sets else np.zeros(0, int)
    return sp.csr_matrix((np.ones(len(cols), np.float32), (rows, cols)), shape=(len(sets), n_tools))


def kernel_to_memory(q_sparse, q_dense, memory, a, gamma):
    """Mixed kernel between requests and every memory entry."""
    k = np.zeros((q_sparse.shape[0], len(memory)), dtype=np.float32)
    if a < 1:
        k += (1.0 - a) * (q_sparse @ memory.sparse.T).toarray()
    if a > 0:
        k += a * np.exp(gamma * (q_dense @ memory.dense.T - 1.0))
    return k


def neighbor_gram(nb, memory, a, gamma):
    """Kernel matrix among the neighbors of each request, shape (requests, M, M)."""
    gram = np.zeros((nb.shape[0], nb.shape[1], nb.shape[1]))
    if a > 0:
        emb = memory.dense[nb]
        gram += a * np.exp(gamma * (np.einsum("bmd,bnd->bmn", emb, emb) - 1.0))
    if a < 1:
        for j in range(nb.shape[0]):
            rows = memory.sparse[nb[j]]
            gram[j] += (1.0 - a) * (rows @ rows.T).toarray()
    return gram


def solve_ridge(gram, kv, lam):
    eye = np.eye(gram.shape[1])
    return np.linalg.solve(gram + lam * eye, kv[..., None].astype(np.float64))[..., 0].astype(np.float32)


def local_ridge(q_sparse, q_dense, memory, a, gamma, lam, n_neighbors, chunk=500):
    """Solve the local kernel ridge regression for each request.

    Returns neighbor indices, kernel values with the request, and weights alpha,
    each of shape (requests, n_neighbors).
    """
    m = min(n_neighbors, len(memory))
    n = q_sparse.shape[0]
    idx = np.zeros((n, m), dtype=np.int64)
    kq = np.zeros((n, m), dtype=np.float32)
    alpha = np.zeros((n, m), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        k_all = kernel_to_memory(q_sparse[s:e], None if q_dense is None else q_dense[s:e], memory, a, gamma)
        nb = top_k(k_all, m)
        kv = np.take_along_axis(k_all, nb, axis=1)
        idx[s:e], kq[s:e] = nb, kv
        alpha[s:e] = solve_ridge(neighbor_gram(nb, memory, a, gamma), kv, lam)
    return idx, kq, alpha


def weight_matrix(idx, weights, n_memory):
    rows = np.repeat(np.arange(idx.shape[0]), idx.shape[1])
    return sp.csr_matrix((weights.ravel(), (rows, idx.ravel())), shape=(idx.shape[0], n_memory))


def tool_readout(idx, alpha, memory):
    return (weight_matrix(idx, alpha, len(memory)) @ memory.labels).toarray()


def set_readout(idx, alpha, memory, n_tools):
    """Score each tool by the support of its strongest logged set.

    Sets with negative support are ignored. Also returns the confidence P*.
    """
    support = (weight_matrix(idx, alpha, len(memory)) @ memory.set_onehot).tocsr()
    out = np.zeros((idx.shape[0], n_tools), dtype=np.float32)
    conf = np.zeros(idx.shape[0], dtype=np.float32)
    for i in range(idx.shape[0]):
        lo, hi = support.indptr[i], support.indptr[i + 1]
        sets, vals = support.indices[lo:hi], support.data[lo:hi]
        keep = vals > 0
        if not keep.any():
            continue
        sets, vals = sets[keep], vals[keep]
        conf[i] = vals.max()
        members = [memory.set_members[s] for s in sets]
        tools = np.concatenate(members)
        np.maximum.at(out[i], tools, np.repeat(vals, [len(x) for x in members]))
    return out, conf


def row_max_normalize(x):
    peak = x.max(axis=1, keepdims=True)
    return np.where(peak > 0, x / np.where(peak > 0, peak, 1.0), 0.0)


@dataclass
class UsageMem:
    """Training-free tool retrieval from a usage log.

    a, gamma      mixture weight and width of the kernel (a = 0 uses TF-IDF only)
    lam           ridge strength of the local regression
    n_neighbors   size M of the neighborhood
    weights       fusion weights of the read-outs
    vote_power    if set, the ridge weights are replaced by kNN votes kq ** vote_power
                  over the same neighbors (used for the ablation)
    """

    a: float = 0.5
    gamma: float = 3.0
    lam: float = 0.1
    n_neighbors: int = 256
    clause_neighbors: int = 64
    clause_lam: float = 0.1
    clause_tau: float = 0.05
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    vote_power: float = None

    def _neighbor_weights(self, q_sparse, q_dense, memory, a, gamma, lam, n_neighbors):
        idx, kq, alpha = local_ridge(q_sparse, q_dense, memory, a, gamma, lam, n_neighbors)
        if self.vote_power is not None:
            alpha = np.maximum(kq, 1e-9) ** self.vote_power
        return idx, alpha

    def fit(self, log_texts, log_sets, tool_texts, log_dense=None, tool_dense=None, build_clauses=True):
        """Store the usage log. No parameters are trained."""
        if self.a > 0 and log_dense is None:
            raise ValueError("a > 0 needs dense embeddings of the logged requests")
        self.n_tools = len(tool_texts)
        self.encoder = SparseEncoder().fit(list(log_texts) + list(tool_texts))
        uniq = {}
        set_ids = np.array([uniq.setdefault(tuple(s), len(uniq)) for s in log_sets])
        set_members = [np.asarray(s, dtype=np.int64) for s in uniq]
        self.memory = Memory(self.encoder.transform(log_texts), log_dense,
                             label_matrix(log_sets, self.n_tools), set_ids, set_members)
        self.tool_sparse = self.encoder.transform(tool_texts)
        self.tool_dense = None if tool_dense is None else np.asarray(tool_dense, dtype=np.float32)
        self.clauses = self._build_clause_memory(log_texts, log_sets) if build_clauses else None
        return self

    def _build_clause_memory(self, log_texts, log_sets):
        """Spread every logged tool over the clauses of its request.

        A tool t of a request with clauses c gets weight softmax_c(cos(c, d_t) / tau)
        on each clause, where d_t is the document of t.
        """
        texts, owner = [], []
        for i, text in enumerate(log_texts):
            parts = split_clauses(text)
            texts.extend(parts)
            owner.extend([i] * len(parts))
        owner = np.asarray(owner)
        clause_sparse = self.encoder.transform(texts)
        rows, cols, vals = [], [], []
        starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
        ends = np.r_[starts[1:], len(owner)]
        for s, e in zip(starts, ends):
            tools = np.asarray(log_sets[owner[s]], dtype=np.int64)
            if e - s == 1:
                w = np.ones((1, len(tools)))
            else:
                sim = (clause_sparse[s:e] @ self.tool_sparse[tools].T).toarray() / self.clause_tau
                sim -= sim.max(axis=0, keepdims=True)
                w = np.exp(sim)
                w /= w.sum(axis=0, keepdims=True)
            r, c = np.nonzero(w > 0)
            rows.append(r + s)
            cols.append(tools[c])
            vals.append(w[r, c])
        labels = sp.csr_matrix((np.concatenate(vals).astype(np.float32),
                                (np.concatenate(rows), np.concatenate(cols))),
                               shape=(len(texts), self.n_tools))
        return Memory(clause_sparse, None, labels)

    def _clause_readout(self, texts):
        parts, owner = [], []
        for i, text in enumerate(texts):
            cl = split_clauses(text)
            parts.extend(cl)
            owner.extend([i] * len(cl))
        q = self.encoder.transform(parts)
        idx, alpha = self._neighbor_weights(q, None, self.clauses, 0.0, 0.0, self.clause_lam, self.clause_neighbors)
        per_clause = tool_readout(idx, alpha, self.clauses)
        agg = sp.csr_matrix((np.ones(len(owner)), (owner, np.arange(len(owner)))), shape=(len(texts), len(owner)))
        return np.asarray(agg @ per_clause)

    def readouts(self, texts, dense=None, which=READOUTS):
        """All requested read-outs for a batch of requests, and the confidence P*."""
        q = self.encoder.transform(texts)
        dense = None if dense is None else np.asarray(dense, dtype=np.float32)
        out = {}
        idx, alpha = self._neighbor_weights(q, dense, self.memory, self.a, self.gamma, self.lam, self.n_neighbors)
        out["tool"] = tool_readout(idx, alpha, self.memory)
        out["set"], conf = set_readout(idx, alpha, self.memory, self.n_tools)
        if "clause" in which and self.clauses is not None:
            out["clause"] = self._clause_readout(texts)
        if "doc_sparse" in which:
            out["doc_sparse"] = (q @ self.tool_sparse.T).toarray()
        if "doc_dense" in which and dense is not None and self.tool_dense is not None:
            out["doc_dense"] = dense @ self.tool_dense.T
        return out, conf

    @staticmethod
    def fuse(readouts, weights):
        total = None
        for name, w in weights.items():
            if w == 0 or name not in readouts:
                continue
            part = w * row_max_normalize(readouts[name])
            total = part if total is None else total + part
        return total

    def score(self, texts, dense=None, chunk=1000, top=None):
        """Fused tool scores (or the ``top`` best tool indices) and confidence P*."""
        which = tuple(n for n, w in self.weights.items() if w != 0) + ("set",)
        scores, confs = [], []
        for s in range(0, len(texts), chunk):
            r, conf = self.readouts(texts[s:s + chunk], None if dense is None else dense[s:s + chunk], which)
            fused = self.fuse(r, self.weights)
            scores.append(fused if top is None else top_k(fused, top))
            confs.append(conf)
        return np.concatenate(scores), np.concatenate(confs)
