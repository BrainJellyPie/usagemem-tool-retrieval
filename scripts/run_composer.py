"""UsageMem with the confidence gate and an LLM composer ("recall or compose").

Requests whose confidence P* is below tau go to an LLM with the top 20
candidates of the memory and the five nearest logged requests. The threshold
tau and the fusion constants w and kappa are chosen on held-out requests.

    ANTHROPIC_API_KEY=... python scripts/run_composer.py --data data/COLT/datasets \\
        --benchmark ToolBenchG2 --encoder openai --provider anthropic --model claude-haiku-5-5

LLM replies are cached in ``outputs/llm_cache`` so that a second call with the
same prompt costs nothing.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from usagemem import BENCHMARKS, load_benchmark  # noqa: E402
from usagemem.composer import GATE_QUANTILES, apply_gate, llm_rankings, make_client, select_gate  # noqa: E402
from usagemem.data import DISPLAY_NAMES  # noqa: E402
from usagemem.encoders import ENCODER_NAMES, load_embeddings  # noqa: E402
from usagemem.evaluation import candidates_and_examples, print_table, read_json, summarize, write_json  # noqa: E402
from usagemem.metrics import ranking_metrics  # noqa: E402
from usagemem.selection import select_usagemem  # noqa: E402
from usagemem.stats import paired_bootstrap  # noqa: E402


def ask_llm(client, view, indices, tool_texts):
    orders = llm_rankings(client, [view["texts"][i] for i in indices], view["top"][indices], tool_texts,
                          [view["examples"][i] for i in indices])
    return dict(zip(indices.tolist(), orders))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--encoder", choices=ENCODER_NAMES + ("none",), default="openai")
    parser.add_argument("--embeddings", default="embeddings")
    parser.add_argument("--provider", choices=("anthropic", "openai"), required=True)
    parser.add_argument("--model", required=True, help="model name of the provider")
    parser.add_argument("--base-url", default=None, help="endpoint of an OpenAI-compatible server")
    parser.add_argument("--api-key-env", default=None, help="environment variable that holds the API key")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    bench = load_benchmark(args.data, args.benchmark)
    emb = load_embeddings(args.embeddings, args.benchmark, args.encoder)
    tag = f"{args.benchmark}_{args.encoder}"
    path = os.path.join(args.out, f"{tag}_settings.json")
    settings = read_json(path) if os.path.exists(path) else select_usagemem(bench, emb)
    client = make_client(args.provider, args.model, os.path.join(args.out, "llm_cache"), args.base_url,
                         args.api_key_env)
    print(f"{DISPLAY_NAMES[args.benchmark]} with {args.provider}/{args.model}")

    hold = candidates_and_examples(bench, settings, emb, "memory", "holdout")
    limit = np.quantile(hold["conf"], max(GATE_QUANTILES))
    asked = np.flatnonzero(hold["conf"] < limit)
    print(f"Held-out: LLM orders for {len(asked)} of {len(hold['texts'])} requests")
    gate = select_gate(hold["top"], hold["conf"], ask_llm(client, hold, asked, bench.tool_texts), hold["sets"])
    print(f"  selected share q = {gate['q']:g}, tau = {gate['tau']:.4f}, w = {gate['w']:g}, kappa = {gate['kappa']:g}")

    test = candidates_and_examples(bench, settings, emb, "train", "test")
    calls_before = dict(client.usage)
    sent = np.flatnonzero(test["conf"] < gate["tau"]) if gate["q"] > 0 else np.zeros(0, dtype=int)
    llm_test = ask_llm(client, test, sent, bench.tool_texts) if len(sent) else {}
    final = apply_gate(test["top"], test["conf"], llm_test, gate["tau"], gate["w"], gate["kappa"])
    calls = {k: client.usage[k] - calls_before[k] for k in client.usage}

    per_query = {"UsageMem": ranking_metrics(test["top"], test["sets"]),
                 "+ gated LLM composer": ranking_metrics(final, test["sets"])}
    new = bench.new_set_mask()
    print(f"\nTest results (%): {len(sent)} of {len(test['texts'])} requests "
          f"({100 * len(sent) / len(test['texts']):.1f}%) sent to the LLM")
    print_table({name: summarize(pq) for name, pq in per_query.items()})
    if new.any():
        print("\nCOMP@5 on logged / new tool sets")
        for name, pq in per_query.items():
            print(f"  {name:24s} {pq['C@5'][~new].mean():6.2f} {pq['C@5'][new].mean():6.2f}")
    test_c5 = paired_bootstrap(per_query["+ gated LLM composer"]["C@5"], per_query["UsageMem"]["C@5"])
    print(f"\nPaired bootstrap on COMP@5, gate minus memory alone: {test_c5['diff']:+.2f} (p = {test_c5['p']:.4f})")
    if calls["calls"]:
        print(f"Tokens per call: {calls['input_tokens'] / calls['calls']:.0f} in, "
              f"{calls['output_tokens'] / calls['calls']:.0f} out")

    write_json(os.path.join(args.out, f"{tag}_gate_{args.provider}_{args.model}.json".replace("/", "_")), {
        "settings": settings, "gate": gate, "sent_share": len(sent) / len(test["texts"]), "test_calls": calls,
        "test": {name: summarize(pq) for name, pq in per_query.items()},
        "test_new_sets": {name: summarize(pq, new) for name, pq in per_query.items()} if new.any() else {},
        "bootstrap_comp5": test_c5})


if __name__ == "__main__":
    main()
