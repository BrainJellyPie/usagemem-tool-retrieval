"""Select UsageMem on held-out requests and evaluate it on the test requests.

    python scripts/run_benchmark.py --data data/COLT/datasets --benchmark ToolBenchG3 --encoder openai --baselines

With ``--encoder none`` the kernel uses TF-IDF only and no embeddings are needed.
Selected settings and test metrics are written to ``outputs/``.
"""

import argparse
import importlib.util
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from usagemem import BENCHMARKS, load_benchmark  # noqa: E402
from usagemem.baselines import (bm25_usage_expansion, dense_zero_shot, distinct_set_knn,  # noqa: E402
                                global_linear_ridge, knn_label_transfer, logged_set_centroid, mlc_head,
                                nearest_logged, tool2vec)
from usagemem.data import DISPLAY_NAMES  # noqa: E402
from usagemem.encoders import ENCODER_NAMES, load_embeddings  # noqa: E402
from usagemem.evaluation import fit_usagemem, print_table, summarize, view, write_json  # noqa: E402
from usagemem.metrics import per_query_metrics, ranking_metrics, selection_score  # noqa: E402
from usagemem.selection import select_usagemem  # noqa: E402
from usagemem.stats import paired_bootstrap  # noqa: E402

KNN_K = (8, 16, 32, 64, 128)
KNN_P = (1.0, 2.0, 4.0, 8.0)
TOOL2VEC_BETA = (0.0, 0.25, 0.5, 1.0)
RIDGE_LAM = (0.1, 1.0, 10.0)


def run_baselines(bench, emb, settings, log=print):
    """Test metrics of the baselines; their settings are chosen on the held-out requests."""
    hold_texts, hold_sets, hold_dense = view(bench, "holdout", emb)
    mem_texts, mem_sets, mem_dense = view(bench, "memory", emb)
    log_texts, log_sets, log_dense = view(bench, "train", emb)
    test_texts, test_sets, test_dense = view(bench, "test", emb)
    n_tools = bench.n_tools
    out = {}

    def held(scores):
        return selection_score(per_query_metrics(scores, hold_sets))

    def evaluate(name, scores):
        out[name] = per_query_metrics(scores, test_sets)
        log(f"  {name}: C@5 {out[name]['C@5'].mean():.2f}")

    if emb is not None:
        tools = emb["tools"]
        evaluate("Dense retrieval, zero-shot", dense_zero_shot(test_dense, tools))
    evaluate("BM25 + usage expansion", bm25_usage_expansion(log_texts, log_sets, bench.tool_texts, test_texts))
    if emb is not None:
        beta = max(TOOL2VEC_BETA, key=lambda b: held(tool2vec(mem_dense, mem_sets, tools, hold_dense, b)))
        evaluate("Tool2Vec", tool2vec(log_dense, log_sets, tools, test_dense, beta))
        evaluate("Logged-set centroid", logged_set_centroid(log_dense, log_sets, test_dense, n_tools))
        lam = max(RIDGE_LAM, key=lambda v: held(global_linear_ridge(mem_dense, mem_sets, hold_dense, n_tools, v)))
        evaluate("Global linear ridge", global_linear_ridge(log_dense, log_sets, test_dense, n_tools, lam))

    a, gamma = settings["a"], settings["gamma"]
    small = fit_usagemem(bench, settings, emb, log_part="memory", build_clauses=False)
    full = fit_usagemem(bench, settings, emb, log_part="train", build_clauses=False)
    hold_nb = nearest_logged(small.encoder.transform(hold_texts), hold_dense, small.memory, a, gamma, max(KNN_K))
    test_nb = nearest_logged(full.encoder.transform(test_texts), test_dense, full.memory, a, gamma, max(KNN_K))

    k, p = max(itertools.product(KNN_K, KNN_P), key=lambda c: held(knn_label_transfer(small.memory, hold_nb, *c)))
    evaluate("kNN label transfer", knn_label_transfer(full.memory, test_nb, k, p))
    cfg = max(itertools.product(KNN_K, KNN_P, ("sum", "max")),
              key=lambda c: held(distinct_set_knn(small.memory, n_tools, hold_nb, *c)))
    evaluate("Distinct-set kNN", distinct_set_knn(full.memory, n_tools, test_nb, *cfg))

    if emb is not None:
        if importlib.util.find_spec("torch") is None:
            log("  MLC head needs PyTorch and is left out")
        else:
            predict = mlc_head(mem_dense, mem_sets, n_tools, hold_dense, hold_sets,
                               selection=lambda s, g: selection_score(per_query_metrics(s, g)))
            evaluate("MLC head", predict(test_dense))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder that contains the benchmark folders")
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--encoder", choices=ENCODER_NAMES + ("none",), default="none")
    parser.add_argument("--embeddings", default="embeddings")
    parser.add_argument("--baselines", action="store_true", help="also evaluate the baselines")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    start = time.time()
    bench = load_benchmark(args.data, args.benchmark)
    emb = load_embeddings(args.embeddings, args.benchmark, args.encoder)
    print(f"{DISPLAY_NAMES[args.benchmark]}: {bench.n_tools} tools, {len(bench.train_texts)} logged requests "
          f"({len(bench.holdout_idx)} held out), {len(bench.test_texts)} test requests")

    print("Selecting UsageMem on held-out requests")
    settings = select_usagemem(bench, emb)
    tag = f"{args.benchmark}_{args.encoder}"
    write_json(os.path.join(args.out, f"{tag}_settings.json"), settings)

    model = fit_usagemem(bench, settings, emb)
    test_texts, test_sets, test_dense = view(bench, "test", emb)
    top, _ = model.score(test_texts, test_dense, top=5)
    per_query = {"UsageMem": ranking_metrics(top, test_sets)}
    if args.baselines:
        print("Baselines")
        per_query.update(run_baselines(bench, emb, settings))

    new = bench.new_set_mask()
    print(f"\nTest results (%), encoder: {args.encoder}")
    print_table({name: summarize(pq) for name, pq in per_query.items()})
    print(f"\nCOMP@5 on {int((~new).sum())} requests with a logged tool set and {int(new.sum())} with a new one")
    for name, pq in per_query.items():
        print(f"  {name:28s} {pq['C@5'][~new].mean():6.2f} {pq['C@5'][new].mean():6.2f}" if new.any()
              else f"  {name:28s} {pq['C@5'].mean():6.2f}")

    tests = {}
    for name, pq in per_query.items():
        if name != "UsageMem":
            tests[name] = paired_bootstrap(per_query["UsageMem"]["C@5"], pq["C@5"])
    if tests:
        print("\nPaired bootstrap on COMP@5, UsageMem minus baseline")
        for name, t in tests.items():
            print(f"  {name:28s} {t['diff']:+6.2f}  95% interval [{t['low']:+.2f}, {t['high']:+.2f}]  p = {t['p']:.4f}")

    write_json(os.path.join(args.out, f"{tag}_results.json"), {
        "benchmark": args.benchmark, "encoder": args.encoder, "settings": settings,
        "test": {name: summarize(pq) for name, pq in per_query.items()},
        "test_logged_sets": {name: summarize(pq, ~new) for name, pq in per_query.items()},
        "test_new_sets": {name: summarize(pq, new) for name, pq in per_query.items()} if new.any() else {},
        "bootstrap_comp5": tests})
    print(f"\nDone in {time.time() - start:.0f} s; settings and metrics are in {args.out}/")


if __name__ == "__main__":
    main()
