# UsageMem: Training-Free Usage Memory for Tool Retrieval

Code for the WSDM 2027 short paper *Agents Repeat Themselves: Training-Free Usage Memory for Tool Retrieval*.

An LLM agent picks the few tools that a request needs from a large catalog. A deployed agent also keeps a usage log of the requests it served and the tools it called for each of them. UsageMem uses this log as memory and needs no training.

For a new request, UsageMem takes the most similar logged requests and solves a small kernel ridge regression over them in closed form. Near-duplicate logged requests then share one weight instead of voting many times. Tools are scored by four read-outs, which are fused into one ranking:

- **tool**: each tool receives the weight of the neighbors that called it;
- **set**: each logged tool set receives the weight of its neighbors, and a tool is scored by its strongest set;
- **clause**: the same regression over the clauses of logged requests, for requests that combine several needs;
- **document**: the similarity between the request and each tool description, for tools that are rare in the log.

The support of the strongest logged set is a confidence score. When it is low, an LLM can reorder the top candidates with the nearest logged requests as examples, and the two orders are merged.

## Installation

```bash
git clone https://github.com/BrainJellyPie/usagemem-tool-retrieval.git
cd usagemem-tool-retrieval
pip install -r requirements.txt
```

Optional packages:

| Package | Needed for |
|---|---|
| `openai` | OpenAI embeddings, or an LLM behind an OpenAI-compatible endpoint |
| `anthropic` | an LLM through the Anthropic API |
| `sentence-transformers` | BGE-small embeddings |
| `torch` | the MLC head baseline |

## Data

The three benchmarks (ToolLens, ToolBench-I3 and ToolBench-I2) come from the [COLT repository](https://github.com/quchangle1/COLT):

```bash
git clone https://github.com/quchangle1/COLT.git data/COLT
```

Each benchmark folder holds `queries.jsonl`, `corpus.jsonl` (one document per tool) and `qrels/{train,test}.tsv`. The training requests with their tools form the usage log. In the scripts the benchmarks are named `ToolLens`, `ToolBenchG3` (ToolBench-I3) and `ToolBenchG2` (ToolBench-I2).

All settings are chosen on 1,500 requests held out from the training log, with the rest of the log as memory. At test time the whole training log is the memory.

## Usage

### Dense embeddings (optional)

The kernel mixes TF-IDF similarity with the similarity of a frozen text encoder. Without embeddings, UsageMem uses TF-IDF only.

```bash
export OPENAI_API_KEY=...   # only for --encoder openai
python scripts/prepare_embeddings.py --data data/COLT/datasets --encoder openai
python scripts/prepare_embeddings.py --data data/COLT/datasets --encoder bge
```

Embeddings are written to `embeddings/<encoder>/<benchmark>.npz`.

### Main comparison

```bash
python scripts/run_benchmark.py --data data/COLT/datasets --benchmark ToolBenchG3 --encoder openai --baselines
python scripts/run_benchmark.py --data data/COLT/datasets --benchmark ToolLens --encoder none
```

The script selects the kernel, the ridge strength and the fusion weights on the held-out requests and reports Recall, NDCG and COMP at 3 and 5 on the test requests. `--baselines` adds BM25 over tool documents expanded with logged requests, kNN label transfer, kNN with one vote per logged set and, with embeddings, zero-shot dense retrieval, Tool2Vec, logged-set centroids, a global linear ridge map and an MLC head. COMP@5 is also given separately for requests whose tool set appears in the log and for requests with a new combination.

### Analyses

```bash
python scripts/run_analysis.py --data data/COLT/datasets --benchmark ToolBenchG3 --encoder openai \
    --study neighbors lam log_size ablation
```

- `neighbors`: tool read-out with ridge weights and with kNN votes for 4 to 512 neighbors;
- `lam`: tool read-out against the ridge strength;
- `log_size`: UsageMem and kNN label transfer with 2% to 100% of the usage log;
- `ablation`: change of the six-metric average without the set, clause or document read-outs, with the tool read-out alone, and with kNN votes in place of the ridge weights.

### Confidence gate with an LLM composer

```bash
export ANTHROPIC_API_KEY=...
python scripts/run_composer.py --data data/COLT/datasets --benchmark ToolBenchG2 --encoder openai \
    --provider anthropic --model claude-haiku-5-5
```

The threshold and the fusion constants are chosen on the held-out requests. Any OpenAI-compatible server can be used with `--provider openai --base-url <url> --model <name>`. Replies are cached in `outputs/llm_cache/`.

`scripts/run_reranking.py` compares LLM reranking of the top 20 candidates from dense retrieval and from UsageMem, with and without logged examples in the prompt, on 300 sampled test requests.

### Python

```python
from usagemem import UsageMem, load_benchmark
from usagemem.composer import tool_label

bench = load_benchmark("data/COLT/datasets", "ToolLens")
model = UsageMem(a=0.0, lam=0.03, weights={"tool": 1.0, "set": 1.5, "doc_sparse": 0.5})
model.fit(bench.train_texts, bench.train_sets, bench.tool_texts)

top, confidence = model.score(bench.test_texts[:3], top=5)
for request, tools in zip(bench.test_texts[:3], top):
    print(request)
    for t in tools:
        print("   ", tool_label(bench.tool_texts[t], 80))
```

`fit` stores the log and builds the TF-IDF index; there are no trainable parameters. New log entries are added by calling `fit` again with the longer log.

## Repository layout

```
usagemem/
  data.py         benchmark loading and the held-out split
  model.py        local kernel ridge regression and the four read-outs
  selection.py    selection of the kernel, ridge strength and fusion weights
  composer.py     LLM composer, confidence gate and rank fusion
  baselines.py    baselines that read the log or the tool documents
  encoders.py     dense encoders and embedding files
  metrics.py      Recall@K, NDCG@K and COMP@K
  stats.py        paired bootstrap
  evaluation.py   helpers for the scripts
scripts/          embeddings, main comparison, analyses, gate and reranking
```

Scripts write settings and metrics to `outputs/`, which is not tracked.

## Citation

```bibtex
@inproceedings{lee2027usagemem,
  title     = {Agents Repeat Themselves: Training-Free Usage Memory for Tool Retrieval},
  author    = {Lee, Soyeon and Lee, Minhyeok},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining},
  year      = {2027}
}
```

## License

MIT
