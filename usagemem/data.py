"""Loading the tool retrieval benchmarks released with COLT.

Each benchmark directory contains ``queries.jsonl``, ``corpus.jsonl`` (one
document per tool) and ``qrels/{train,test}.tsv``. The training qrels form the
usage log: every training request is paired with the set of tools called for it.
"""

import csv
import json
import os
from dataclasses import dataclass, field

import numpy as np

BENCHMARKS = ("ToolLens", "ToolBenchG3", "ToolBenchG2")
DISPLAY_NAMES = {"ToolLens": "ToolLens", "ToolBenchG3": "ToolBench-I3", "ToolBenchG2": "ToolBench-I2"}


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_qrels(path):
    pairs = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for qid, tid, score in reader:
            if float(score) > 0:
                pairs.setdefault(qid, []).append(tid)
    return pairs


@dataclass
class Benchmark:
    name: str
    tool_texts: list
    train_texts: list
    train_sets: list
    test_texts: list
    test_sets: list
    holdout_idx: np.ndarray = field(default=None)
    memory_idx: np.ndarray = field(default=None)

    @property
    def n_tools(self):
        return len(self.tool_texts)

    def split_holdout(self, size=1500, seed=0):
        """Hold out ``size`` logged requests for model selection.

        The remaining entries act as the usage log during selection. At test
        time the whole training log is used as memory.
        """
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(self.train_texts))
        self.holdout_idx = np.sort(perm[:size])
        self.memory_idx = np.sort(perm[size:])
        return self

    def new_set_mask(self):
        """Boolean mask over test requests whose tool set never occurs in the log."""
        logged = set(self.train_sets)
        return np.array([s not in logged for s in self.test_sets])


def load_benchmark(root, name, holdout=1500, seed=0):
    """Load one benchmark from ``root/name`` and draw the held-out split."""
    base = os.path.join(root, name)
    corpus = _read_jsonl(os.path.join(base, "corpus.jsonl"))
    tool_index = {doc["_id"]: i for i, doc in enumerate(corpus)}
    tool_texts = [(doc.get("title", "") + " " + doc["text"]).strip() for doc in corpus]
    query_text = {q["_id"]: q["text"] for q in _read_jsonl(os.path.join(base, "queries.jsonl"))}

    def split(fname):
        qrels = _read_qrels(os.path.join(base, "qrels", fname))
        texts, sets = [], []
        for qid, tids in qrels.items():
            texts.append(query_text[qid])
            sets.append(tuple(sorted({tool_index[t] for t in tids})))
        return texts, sets

    train_texts, train_sets = split("train.tsv")
    test_texts, test_sets = split("test.tsv")
    bench = Benchmark(name, tool_texts, train_texts, train_sets, test_texts, test_sets)
    return bench.split_holdout(holdout, seed)
