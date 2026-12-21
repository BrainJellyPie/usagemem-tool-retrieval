"""Compute dense embeddings of requests and tool documents for one benchmark.

    python scripts/prepare_embeddings.py --data data/COLT/datasets --benchmark ToolLens --encoder bge
    OPENAI_API_KEY=... python scripts/prepare_embeddings.py --data data/COLT/datasets --benchmark ToolLens --encoder openai
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from usagemem import BENCHMARKS, load_benchmark  # noqa: E402
from usagemem.encoders import ENCODER_NAMES, embedding_path, make_encoder, save_embeddings  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder that contains the benchmark folders")
    parser.add_argument("--benchmark", choices=BENCHMARKS, nargs="+", default=list(BENCHMARKS))
    parser.add_argument("--encoder", choices=ENCODER_NAMES, required=True)
    parser.add_argument("--embeddings", default="embeddings", help="output folder")
    args = parser.parse_args()

    encode = make_encoder(args.encoder)
    for name in args.benchmark:
        bench = load_benchmark(args.data, name)
        path = embedding_path(args.embeddings, name, args.encoder)
        print(f"{name}: {len(bench.train_texts)} logged requests, {len(bench.test_texts)} test requests, "
              f"{bench.n_tools} tools")
        save_embeddings(path, encode(bench.train_texts), encode(bench.test_texts), encode(bench.tool_texts))
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
