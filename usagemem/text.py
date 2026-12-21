"""Sparse text features and clause splitting."""

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_CLAUSE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|;")


class SparseEncoder:
    """TF-IDF over word unigrams and bigrams with L2-normalized rows."""

    def __init__(self, min_df=1):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=min_df,
                                          dtype=np.float32)

    def fit(self, texts):
        self.vectorizer.fit(texts)
        return self

    def transform(self, texts):
        return self.vectorizer.transform(texts).tocsr()


def split_clauses(text, min_words=3):
    """Split a request at sentence boundaries and semicolons.

    Fragments with fewer than ``min_words`` words are dropped. A request
    without any valid fragment is returned as a single clause.
    """
    parts = [p.strip() for p in _CLAUSE_BOUNDARY.split(text)]
    parts = [p for p in parts if len(p.split()) >= min_words]
    return parts if parts else [text]
