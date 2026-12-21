"""Frozen dense text encoders and embedding files.

Embeddings are computed once per benchmark and stored as
``<root>/<encoder>/<benchmark>.npz`` with the arrays ``train``, ``test`` and
``tools``. All rows are L2-normalized.
"""

import os

import numpy as np

ENCODER_NAMES = ("openai", "bge")


def _normalize(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def openai_encoder(model="text-embedding-3-small", dimensions=512, api_key_env="OPENAI_API_KEY", batch_size=256,
                   max_chars=8000):
    """Embeddings from the OpenAI API. The key is read from an environment variable."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ[api_key_env])

    def encode(texts):
        out = []
        for s in range(0, len(texts), batch_size):
            batch = [(t[:max_chars] if t.strip() else " ") for t in texts[s:s + batch_size]]
            resp = client.embeddings.create(model=model, input=batch, dimensions=dimensions)
            out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return _normalize(out)

    return encode


def sentence_transformer_encoder(model="BAAI/bge-small-en-v1.5", batch_size=128):
    """Embeddings from a local sentence-transformers model."""
    from sentence_transformers import SentenceTransformer

    net = SentenceTransformer(model)

    def encode(texts):
        return _normalize(net.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                     show_progress_bar=False))

    return encode


def make_encoder(name):
    if name == "openai":
        return openai_encoder()
    if name == "bge":
        return sentence_transformer_encoder()
    raise ValueError(f"unknown encoder {name!r}, expected one of {ENCODER_NAMES}")


def embedding_path(root, benchmark, encoder):
    return os.path.join(root, encoder, f"{benchmark}.npz")


def save_embeddings(path, train, test, tools):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, train=train, test=test, tools=tools)


def load_embeddings(root, benchmark, encoder):
    """Embeddings for one benchmark, or None for the TF-IDF-only variant."""
    if encoder in (None, "none"):
        return None
    path = embedding_path(root, benchmark, encoder)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; create it with scripts/prepare_embeddings.py")
    data = np.load(path)
    return {"train": data["train"], "test": data["test"], "tools": data["tools"]}
