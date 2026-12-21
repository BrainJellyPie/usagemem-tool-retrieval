"""LLM composer and the confidence gate ("recall or compose").

Requests whose confidence P* falls below a threshold tau are sent to an LLM
together with the top candidates of the memory and the most similar logged
requests. The LLM order and the memory order are merged by weighted reciprocal
rank fusion,

    score_t = w / (kappa + r_mem(t)) + 1 / (kappa + r_llm(t)).
"""

import hashlib
import json
import os
import re

import numpy as np

from .metrics import ranking_metrics, selection_score


def tool_label(doc, max_len=160):
    """A short, readable description of a tool document."""
    fields = dict(re.findall(r"(tool_name|api_name|api_description):\s*([^,]*)", doc))
    if fields:
        label = " / ".join(v.strip() for k, v in fields.items() if k != "api_description" and v.strip())
        desc = fields.get("api_description", "").strip()
        text = f"{label}: {desc}" if desc else label
    else:
        text = doc
    return text[:max_len]


def build_prompt(request, candidates, tool_texts, examples=None):
    lines = ["You choose the tools that an assistant should call for a user request.", "", "Candidate tools:"]
    for j, t in enumerate(candidates, 1):
        lines.append(f"[{j}] {tool_label(tool_texts[t])}")
    if examples:
        lines += ["", "Similar past requests and the tools that were called for them:"]
        for text, tools in examples:
            names = "; ".join(tool_label(tool_texts[t], 80) for t in tools)
            lines.append(f"- {text} -> {names}")
    lines += ["", f"Request: {request}", "",
              f"Rank all {len(candidates)} candidates from most to least useful for this request. "
              "Reply with the candidate numbers only, separated by commas."]
    return "\n".join(lines)


def parse_ranking(reply, candidates):
    """Map the numbers in a reply to tool indices; missing candidates keep their order."""
    order = []
    for tok in re.findall(r"\d+", reply):
        j = int(tok) - 1
        if 0 <= j < len(candidates) and candidates[j] not in order:
            order.append(candidates[j])
    return order + [t for t in candidates if t not in order]


class CachedClient:
    """Wraps a ``complete(prompt) -> dict`` function with an on-disk cache.

    ``complete`` returns the reply text with the input and output token counts.
    Token counts of every call, cached or not, are summed in ``usage``.
    """

    def __init__(self, complete, name, cache_dir="outputs/llm_cache"):
        self.complete, self.name = complete, name
        os.makedirs(cache_dir, exist_ok=True)
        self.path = os.path.join(cache_dir, re.sub(r"[^A-Za-z0-9._-]", "_", name) + ".jsonl")
        self.cache = {}
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec

    def __call__(self, prompt):
        key = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
        if key not in self.cache:
            try:
                rec = dict(self.complete(prompt), key=key)
            except Exception as err:  # the memory order is kept for this request
                print(f"LLM request not answered: {err}")
                return ""
            self.cache[key] = rec
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        rec = self.cache[key]
        self.usage["calls"] += 1
        self.usage["input_tokens"] += rec.get("input_tokens", 0)
        self.usage["output_tokens"] += rec.get("output_tokens", 0)
        return rec["text"]


def openai_compatible(model, base_url=None, api_key_env="OPENAI_API_KEY", max_tokens=3000):
    """Chat completion through the OpenAI API or, with ``base_url``, any compatible endpoint."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ[api_key_env], base_url=base_url)
    if base_url is None:
        options = {"max_completion_tokens": max_tokens}
    else:
        options = {"max_tokens": max_tokens, "temperature": 0}

    def complete(prompt):
        out = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], **options)
        usage = out.usage
        return {"text": out.choices[0].message.content or "",
                "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "output_tokens": getattr(usage, "completion_tokens", 0) or 0}

    return complete


def anthropic_messages(model, api_key_env="ANTHROPIC_API_KEY", max_tokens=3000):
    """Chat completion through the Anthropic Messages API."""
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ[api_key_env])

    def complete(prompt):
        out = client.messages.create(model=model, max_tokens=max_tokens,
                                     messages=[{"role": "user", "content": prompt}])
        return {"text": "".join(block.text for block in out.content if getattr(block, "type", "") == "text"),
                "input_tokens": out.usage.input_tokens, "output_tokens": out.usage.output_tokens}

    return complete


def make_client(provider, model, cache_dir, base_url=None, api_key_env=None):
    if provider == "anthropic":
        complete = anthropic_messages(model, api_key_env or "ANTHROPIC_API_KEY")
    elif provider == "openai":
        complete = openai_compatible(model, base_url, api_key_env or "OPENAI_API_KEY")
    else:
        raise ValueError(f"unknown provider {provider!r}")
    return CachedClient(complete, f"{provider}_{model}", cache_dir)


def llm_rankings(client, requests, candidate_lists, tool_texts, examples=None):
    """LLM order of the candidates of each request; ``examples`` holds (text, tools) pairs per request."""
    out = []
    for i, (req, cand) in enumerate(zip(requests, candidate_lists)):
        prompt = build_prompt(req, list(cand), tool_texts, None if examples is None else examples[i])
        out.append(parse_ranking(client(prompt), list(cand)))
    return np.array(out)


def rrf_merge(memory_rank, llm_rank, w=1.5, kappa=2.0):
    """Weighted reciprocal rank fusion of two orders over the same candidates."""
    pos_llm = {t: r for r, t in enumerate(llm_rank, 1)}
    score = {t: w / (kappa + r) + 1.0 / (kappa + pos_llm.get(t, len(llm_rank) + 1))
             for r, t in enumerate(memory_rank, 1)}
    return sorted(memory_rank, key=lambda t: -score[t])


def apply_gate(memory_top, confidence, llm_top, tau, w, kappa):
    """Rankings that keep the memory order where P* >= tau and fuse it with the LLM order elsewhere.

    ``llm_top`` maps a request index to its LLM order.
    """
    out = memory_top.copy()
    for i in np.flatnonzero(confidence < tau):
        if i in llm_top:
            out[i] = rrf_merge(list(memory_top[i]), list(llm_top[i]), w, kappa)
    return out


GATE_QUANTILES = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
GATE_WEIGHTS = (1.0, 1.5, 2.0, 3.0)
GATE_KAPPAS = (2.0, 5.0, 10.0, 60.0)


def select_gate(memory_top, confidence, llm_top, gold, quantiles=GATE_QUANTILES, ws=GATE_WEIGHTS, kappas=GATE_KAPPAS):
    """Choose tau, w and kappa on held-out requests.

    tau is the q-quantile of the held-out confidence, so q is the share of
    requests sent to the LLM; q = 0 sends none. ``llm_top`` must cover the
    requests below the largest quantile.
    """
    best = {"q": 0.0, "tau": float(confidence.min()), "w": ws[0], "kappa": kappas[0],
            "score": selection_score(ranking_metrics(memory_top, gold))}
    for q in quantiles:
        if q == 0:
            continue
        tau = float(np.quantile(confidence, q))
        for w in ws:
            for kappa in kappas:
                s = selection_score(ranking_metrics(apply_gate(memory_top, confidence, llm_top, tau, w, kappa), gold))
                if s > best["score"] + 1e-9:
                    best = {"q": q, "tau": tau, "w": w, "kappa": kappa, "score": s}
    return best
