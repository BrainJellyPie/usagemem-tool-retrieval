"""Baselines that read the usage log or tool documents with a frozen encoder.

Every function returns a score matrix of shape (requests, tools). Settings
marked as tunable are chosen on held-out requests in ``scripts/run_benchmark.py``.
"""

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from .metrics import top_k
from .model import kernel_to_memory, label_matrix, weight_matrix


def dense_zero_shot(q_dense, tool_dense):
    """Cosine between request and tool document embeddings."""
    return q_dense @ tool_dense.T


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, docs):
        self.vec = CountVectorizer(lowercase=True)
        tf = self.vec.fit_transform(docs).tocsc().astype(np.float32)
        n = tf.shape[0]
        df = np.diff(tf.indptr)
        self.idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        length = np.asarray(tf.sum(axis=1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * length / length.mean())
        tf = tf.tocsr()
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        tf.data = tf.data * (self.k1 + 1) / (tf.data + norm[rows])
        self.weights = (tf @ sp.diags(self.idf)).T.tocsr()
        return self

    def score(self, queries):
        q = self.vec.transform(queries)
        q.data[:] = 1.0
        return (q @ self.weights).toarray()


def bm25_usage_expansion(log_texts, log_sets, tool_texts, queries, max_requests=1000):
    """BM25 over tool documents expanded with the logged requests that called each tool."""
    expansion = [[] for _ in tool_texts]
    for text, tools in zip(log_texts, log_sets):
        for t in tools:
            if len(expansion[t]) < max_requests:
                expansion[t].append(text)
    docs = [d + " " + " ".join(e) for d, e in zip(tool_texts, expansion)]
    return BM25().fit(docs).score(queries)


def tool2vec(log_dense, log_sets, tool_dense, q_dense, beta=0.5):
    """Tool vectors from the mean embedding of their usage requests plus the document."""
    labels = label_matrix(log_sets, tool_dense.shape[0])
    count = np.asarray(labels.sum(axis=0)).ravel()
    usage = (labels.T @ log_dense) / np.maximum(count, 1)[:, None]
    vec = usage + beta * tool_dense
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
    return q_dense @ vec.T


def logged_set_centroid(log_dense, log_sets, q_dense, n_tools):
    """Rank logged sets by the cosine to their mean request; tools take their best set."""
    uniq = {}
    sid = np.array([uniq.setdefault(tuple(s), len(uniq)) for s in log_sets])
    onehot = sp.csr_matrix((np.ones(len(sid)), (sid, np.arange(len(sid)))), shape=(len(uniq), len(sid)))
    cent = onehot @ log_dense
    cent /= np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-9)
    set_score = q_dense @ cent.T
    member = label_matrix(list(uniq), n_tools).tocsc()
    out = np.full((q_dense.shape[0], n_tools), -np.inf, dtype=np.float32)
    for t in range(n_tools):
        sets = member.indices[member.indptr[t]:member.indptr[t + 1]]
        if len(sets):
            out[:, t] = set_score[:, sets].max(axis=1)
    return np.where(np.isfinite(out), out, set_score.min() - 1.0)


def global_linear_ridge(log_dense, log_sets, q_dense, n_tools, lam=1.0):
    """One linear map from request embeddings to tool indicators."""
    y = label_matrix(log_sets, n_tools)
    gram = log_dense.T @ log_dense + lam * np.eye(log_dense.shape[1])
    w = np.linalg.solve(gram, np.asarray((y.T @ log_dense).T))
    return q_dense @ w


def nearest_logged(q_sparse, q_dense, memory, a, gamma, k, chunk=500):
    """Indices and kernel values of the k nearest logged requests, in descending order."""
    k = min(k, len(memory))
    idx = np.zeros((q_sparse.shape[0], k), dtype=np.int64)
    kq = np.zeros((q_sparse.shape[0], k), dtype=np.float32)
    for s in range(0, q_sparse.shape[0], chunk):
        e = min(q_sparse.shape[0], s + chunk)
        k_all = kernel_to_memory(q_sparse[s:e], None if q_dense is None else q_dense[s:e], memory, a, gamma)
        idx[s:e] = top_k(k_all, k)
        kq[s:e] = np.take_along_axis(k_all, idx[s:e], axis=1)
    return idx, kq


def knn_label_transfer(memory, neighbors, k=32, p=1.0):
    """Similarity-weighted vote of the k nearest logged requests under the UsageMem kernel.

    ``neighbors`` is the output of ``nearest_logged`` with at least k columns.
    """
    idx, kq = neighbors
    idx, kq = idx[:, :k], kq[:, :k]
    w = np.maximum(kq, 1e-9) ** p
    return (weight_matrix(idx, w, len(memory)) @ memory.labels).toarray()


def distinct_set_knn(memory, n_tools, neighbors, k=32, p=1.0, aggregate="sum"):
    """kNN voting in which each logged set votes once, with its best neighbor's similarity."""
    idx, kq = neighbors
    idx, kq = idx[:, :k], kq[:, :k]
    w = np.maximum(kq, 1e-9) ** p
    sets = memory.set_ids[idx]
    out = np.zeros((idx.shape[0], n_tools), dtype=np.float32)
    for i in range(idx.shape[0]):
        u, inv = np.unique(sets[i], return_inverse=True)
        best = np.zeros(len(u))
        np.maximum.at(best, inv, w[i])
        tools = np.concatenate([memory.set_members[s] for s in u])
        vals = np.repeat(best, [len(memory.set_members[s]) for s in u]).astype(np.float32)
        (np.add if aggregate == "sum" else np.maximum).at(out[i], tools, vals)
    return out


def mlc_head(log_dense, log_sets, n_tools, val_dense, val_sets, epochs=40, lr=1e-3, batch_size=256,
             hidden=1024, seed=0, selection=None):
    """Two-layer classifier trained with cross-entropy over the tools of each request.

    The epoch with the best ``selection`` score on the validation requests is kept.
    Requires PyTorch.
    """
    import torch

    torch.manual_seed(seed)
    x = torch.tensor(log_dense, dtype=torch.float32)
    y = torch.tensor(label_matrix(log_sets, n_tools).toarray(), dtype=torch.float32)
    y = y / y.sum(dim=1, keepdim=True)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.GELU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(hidden, n_tools))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    val = torch.tensor(val_dense, dtype=torch.float32)
    best, best_state = -np.inf, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(x))
        for s in range(0, len(x), batch_size):
            b = perm[s:s + batch_size]
            loss = -(y[b] * torch.log_softmax(net(x[b]), dim=1)).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            score = selection(net(val).numpy(), val_sets)
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()

    def predict(q_dense):
        with torch.no_grad():
            return net(torch.tensor(q_dense, dtype=torch.float32)).numpy()

    return predict
