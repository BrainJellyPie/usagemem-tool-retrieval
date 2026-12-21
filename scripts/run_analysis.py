"""Analyses of UsageMem: ridge weights against kNN votes, ridge strength, log size and ablation.

    python scripts/run_analysis.py --data data/COLT/datasets --benchmark ToolBenchG3 --encoder openai \\
        --study neighbors lam log_size ablation

Settings come from ``outputs/<benchmark>_<encoder>_settings.json`` when it
exists (see run_benchmark.py) and are selected on held-out requests otherwise.
On ToolBenchG2 the test requests are subsampled to 2,000 unless --sample is given.
"""

import argparse
import dataclasses
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from usagemem import BENCHMARKS, load_benchmark  # noqa: E402
from usagemem.baselines import knn_label_transfer, nearest_logged  # noqa: E402
from usagemem.data import DISPLAY_NAMES  # noqa: E402
from usagemem.encoders import ENCODER_NAMES, load_embeddings  # noqa: E402
from usagemem.evaluation import fit_usagemem, read_json, sample_indices, summarize, view, write_json  # noqa: E402
from usagemem.metrics import METRICS, per_query_metrics, ranking_metrics, selection_score  # noqa: E402
from usagemem.model import neighbor_gram, solve_ridge, tool_readout  # noqa: E402
from usagemem.selection import select_usagemem, select_weights  # noqa: E402

NEIGHBORS = (4, 8, 16, 32, 64, 128, 256, 512)
LAMBDAS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
LOG_SHARES = (0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
VOTE_POWERS = (1.0, 2.0, 4.0, 8.0)
READOUT_NAMES = ("set", "clause", "doc_sparse", "doc_dense")


def comp5(scores_or_top, gold, ranked=False):
    pq = ranking_metrics(scores_or_top, gold) if ranked else per_query_metrics(scores_or_top, gold)
    return float(pq["C@5"].mean())


def queries(bench, emb, idx):
    texts, sets, dense = view(bench, "test", emb)
    return [texts[i] for i in idx], [sets[i] for i in idx], None if dense is None else dense[idx]


def study_neighbors(bench, emb, settings, idx):
    """Tool read-out with ridge weights and with kNN votes over the same M neighbors."""
    model = fit_usagemem(bench, settings, emb, build_clauses=False)
    texts, gold, dense = queries(bench, emb, idx)
    q = model.encoder.transform(texts)
    nb_all, kq_all = nearest_logged(q, dense, model.memory, settings["a"], settings["gamma"], max(NEIGHBORS))
    out = {}
    for m in NEIGHBORS:
        p = max(VOTE_POWERS, key=lambda v: _held_knn(bench, emb, settings, m, v))
        ridge = []
        for s in range(0, len(texts), 250):
            nb, kv = nb_all[s:s + 250, :m], kq_all[s:s + 250, :m]
            gram = neighbor_gram(nb, model.memory, settings["a"], settings["gamma"])
            ridge.append(tool_readout(nb, solve_ridge(gram, kv, settings["lam"]), model.memory))
        out[m] = {"ridge": comp5(np.concatenate(ridge), gold),
                  "knn": comp5(knn_label_transfer(model.memory, (nb_all, kq_all), m, p), gold), "p": p}
        print(f"  M = {m:3d}: ridge {out[m]['ridge']:6.2f}, kNN votes (p = {p:g}) {out[m]['knn']:6.2f}")
    return out


def study_lam(bench, emb, settings, idx):
    """Tool read-out against the ridge strength lambda."""
    model = fit_usagemem(bench, settings, emb, build_clauses=False)
    texts, gold, dense = queries(bench, emb, idx)
    q = model.encoder.transform(texts)
    nb_all, kq_all = nearest_logged(q, dense, model.memory, settings["a"], settings["gamma"], model.n_neighbors)
    scores = {lam: [] for lam in LAMBDAS}
    for s in range(0, len(texts), 250):
        nb, kv = nb_all[s:s + 250], kq_all[s:s + 250]
        gram = neighbor_gram(nb, model.memory, settings["a"], settings["gamma"])
        for lam in LAMBDAS:
            scores[lam].append(tool_readout(nb, solve_ridge(gram, kv, lam), model.memory))
    out = {lam: comp5(np.concatenate(v), gold) for lam, v in scores.items()}
    for lam, v in out.items():
        print(f"  lambda = {lam:g}: {v:6.2f}")
    return out


def study_log_size(bench, emb, settings, idx, seed=0):
    """UsageMem and kNN label transfer with a random share of the usage log."""
    texts, gold, dense = queries(bench, emb, idx)
    k, p = max(itertools.product((8, 16, 32, 64, 128), VOTE_POWERS),
               key=lambda c: _held_knn(bench, emb, settings, *c))
    order = np.random.default_rng(seed).permutation(len(bench.train_texts))
    out = {}
    for share in LOG_SHARES:
        keep = np.sort(order[:max(1, int(round(share * len(order))))])
        part = dataclasses.replace(bench, train_texts=[bench.train_texts[i] for i in keep],
                                   train_sets=[bench.train_sets[i] for i in keep])
        part_emb = None if emb is None else dict(emb, train=emb["train"][keep])
        model = fit_usagemem(part, settings, part_emb)
        top, _ = model.score(texts, dense, top=5)
        nb = nearest_logged(model.encoder.transform(texts), dense, model.memory, settings["a"], settings["gamma"], k)
        out[share] = {"usagemem": comp5(top, gold, ranked=True), "knn": comp5(knn_label_transfer(model.memory, nb, k, p), gold)}
        print(f"  {100 * share:5.1f}% of the log: UsageMem {out[share]['usagemem']:6.2f}, kNN {out[share]['knn']:6.2f}")
    return out


_held_cache = {}


def _held_knn(bench, emb, settings, k, p):
    """Held-out score of kNN label transfer with k neighbors and vote exponent p."""
    if "nb" not in _held_cache:
        small = fit_usagemem(bench, settings, emb, log_part="memory", build_clauses=False)
        texts, gold, dense = view(bench, "holdout", emb)
        nb = nearest_logged(small.encoder.transform(texts), dense, small.memory, settings["a"], settings["gamma"],
                            max(NEIGHBORS))
        _held_cache.update(nb=nb, memory=small.memory, gold=gold)
    scores = knn_label_transfer(_held_cache["memory"], _held_cache["nb"], k, p)
    return selection_score(per_query_metrics(scores, _held_cache["gold"]))


def study_ablation(bench, emb, settings, idx):
    """Change of the six-metric average when parts of UsageMem are removed.

    The fusion weights of every variant are chosen again on held-out requests.
    """
    available = [n for n in READOUT_NAMES if n != "doc_dense" or emb is not None]
    variants = {
        "full": (available, None),
        "w/o sets": ([n for n in available if n != "set"], None),
        "w/o clauses": ([n for n in available if n != "clause"], None),
        "w/o docs": ([n for n in available if not n.startswith("doc")], None),
        "tools only": ([], None),
        "kNN voting": (available, VOTE_POWERS),
    }
    h_texts, h_gold, h_dense = view(bench, "holdout", emb)
    texts, gold, dense = queries(bench, emb, idx)
    new = np.array([s not in set(bench.train_sets) for s in gold])
    out = {}
    for name, (names, powers) in variants.items():
        best = None
        for p in (powers or (None,)):
            small = fit_usagemem(bench, settings, emb, log_part="memory", build_clauses=True, vote_power=p)
            r, _ = small.readouts(h_texts, h_dense, which=("tool",) + tuple(names))
            weights, score = select_weights(r, h_gold, names)
            if best is None or score > best[0]:
                best = (score, weights, p)
        _, weights, p = best
        model = fit_usagemem(bench, dict(settings, weights=weights), emb, vote_power=p)
        top, _ = model.score(texts, dense, top=5)
        pq = ranking_metrics(top, gold)
        out[name] = {"all": summarize(pq), "new": summarize(pq, new) if new.any() else None, "weights": weights}
    base = out["full"]
    for name, res in out.items():
        if name == "full":
            continue
        d_all = np.mean([res["all"][m] - base["all"][m] for m in METRICS])
        line = f"  {name:12s} {d_all:+6.2f}"
        if res["new"] is not None:
            line += f"   new tool sets {np.mean([res['new'][m] - base['new'][m] for m in METRICS]):+6.2f}"
        print(line)
    return out


STUDIES = {"neighbors": study_neighbors, "lam": study_lam, "log_size": study_log_size, "ablation": study_ablation}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--encoder", choices=ENCODER_NAMES + ("none",), default="none")
    parser.add_argument("--embeddings", default="embeddings")
    parser.add_argument("--study", choices=tuple(STUDIES), nargs="+", default=list(STUDIES))
    parser.add_argument("--sample", type=int, default=None, help="number of sampled test requests")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    bench = load_benchmark(args.data, args.benchmark)
    emb = load_embeddings(args.embeddings, args.benchmark, args.encoder)
    tag = f"{args.benchmark}_{args.encoder}"
    path = os.path.join(args.out, f"{tag}_settings.json")
    settings = read_json(path) if os.path.exists(path) else select_usagemem(bench, emb)
    sample = args.sample if args.sample is not None else (2000 if args.benchmark == "ToolBenchG2" else None)
    idx = sample_indices(len(bench.test_texts), sample, seed=0)
    print(f"{DISPLAY_NAMES[args.benchmark]}: {len(idx)} test requests, settings {settings}")

    results = {}
    for name in args.study:
        print(f"\n{name}")
        results[name] = STUDIES[name](bench, emb, settings, idx)
    write_json(os.path.join(args.out, f"{tag}_analysis.json"), {str(k): v for k, v in results.items()})


if __name__ == "__main__":
    main()
