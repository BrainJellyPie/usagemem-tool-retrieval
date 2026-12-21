"""LLM reranking of 20 candidates on a fixed sample of test requests.

Three settings are compared on the same requests: the LLM reorders the top 20
of dense retrieval, the top 20 of UsageMem, and the top 20 of UsageMem with the
five nearest logged requests in the prompt.

    ANTHROPIC_API_KEY=... python scripts/run_reranking.py --data data/COLT/datasets \\
        --benchmark ToolLens --encoder openai --provider anthropic --model claude-haiku-5-5
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from usagemem import BENCHMARKS, load_benchmark  # noqa: E402
from usagemem.baselines import dense_zero_shot  # noqa: E402
from usagemem.composer import llm_rankings, make_client  # noqa: E402
from usagemem.encoders import ENCODER_NAMES, load_embeddings  # noqa: E402
from usagemem.evaluation import (candidates_and_examples, print_table, read_json, sample_indices,  # noqa: E402
                                 summarize, write_json)
from usagemem.metrics import ranking_metrics, top_k  # noqa: E402
from usagemem.selection import select_usagemem  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--encoder", choices=ENCODER_NAMES, default="openai")
    parser.add_argument("--embeddings", default="embeddings")
    parser.add_argument("--provider", choices=("anthropic", "openai"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--requests", type=int, default=300, help="number of sampled test requests")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    bench = load_benchmark(args.data, args.benchmark)
    emb = load_embeddings(args.embeddings, args.benchmark, args.encoder)
    tag = f"{args.benchmark}_{args.encoder}"
    path = os.path.join(args.out, f"{tag}_settings.json")
    settings = read_json(path) if os.path.exists(path) else select_usagemem(bench, emb)
    client = make_client(args.provider, args.model, os.path.join(args.out, "llm_cache"), args.base_url,
                         args.api_key_env)

    test = candidates_and_examples(bench, settings, emb, "train", "test")
    idx = sample_indices(len(test["texts"]), args.requests, seed=0)
    texts = [test["texts"][i] for i in idx]
    gold = [test["sets"][i] for i in idx]
    dense_top = top_k(dense_zero_shot(emb["test"][idx], emb["tools"]), 20)
    mem_top = test["top"][idx]
    examples = [test["examples"][i] for i in idx]

    orders = {
        "Dense retrieval": dense_top,
        "UsageMem": mem_top,
        "LLM on dense candidates": llm_rankings(client, texts, dense_top, bench.tool_texts),
        "LLM on UsageMem candidates": llm_rankings(client, texts, mem_top, bench.tool_texts),
        "LLM on UsageMem candidates + logged examples": llm_rankings(client, texts, mem_top, bench.tool_texts,
                                                                     examples),
    }
    results = {name: summarize(ranking_metrics(np.asarray(o), gold)) for name, o in orders.items()}
    print(f"{len(idx)} test requests, {args.provider}/{args.model}")
    print_table(results)
    write_json(os.path.join(args.out, f"{tag}_rerank_{args.provider}_{args.model}.json".replace("/", "_")),
               {"requests": len(idx), "results": results})


if __name__ == "__main__":
    main()
