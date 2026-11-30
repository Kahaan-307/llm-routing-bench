"""Add packaged-tool routers to an existing scores_<tag>.json (no new LLM calls, all free/local).
  routellm_bert    : RouteLLM BERT router (HF checkpoint routellm/bert_gpt4_augmented, runs locally)
  litellm_complex  : LiteLLM complexity_router rule-based scorer (offline)
(RouteLLM 'mf' is skipped: its embeddings need a paid OpenAI key.)
Usage:  pip install routellm litellm      (inside your venv)
        python ext_packaged.py --local llama3.1:8b [--only routellm|litellm]
Then:   python analyze.py --local llama3.1:8b   (new routers appear automatically)
"""
import argparse, json, re, time
import numpy as np
import config as C

ap = argparse.ArgumentParser(); ap.add_argument("--local", required=True)
ap.add_argument("--only", choices=["routellm", "litellm"])
a = ap.parse_args()
tag = a.local.replace(":", "_").replace("/", "_")
cache = [json.loads(l) for l in open(f"cache_{tag}.jsonl", encoding="utf-8")]
S = json.load(open(f"scores_{tag}.json"))
ids = list(S["split"].keys())
prompt = {r["id"]: r["prompt"] for r in cache}
rawp = lambda p: re.split(r"\n\n(Solve step by step|Answer with|End with)", p)[0]  # drop our own instruction suffix

def add(name, fn):
    t = time.time(); sc = {}
    for i in ids:
        sc[i] = float(fn(rawp(prompt[i])))
    ms = (time.time() - t) / len(ids) * 1000
    S["routers"][name] = dict(scores=sc, overhead_ms=ms, cascade=False)
    print(f"{name}: {len(sc)} prompts, {ms:.1f} ms/prompt")

if a.only in (None, "routellm"):
    try:
        from routellm.routers.routers import BERTRouter
        r = BERTRouter("routellm/bert_gpt4_augmented")
        add("routellm_bert", r.calculate_strong_win_rate)   # P(strong wins): high = send to strong
    except Exception as e:
        print("routellm skipped:", type(e).__name__, e)

if a.only in (None, "litellm"):
    try:
        from litellm.router_strategy.complexity_router import ComplexityRouter
        from unittest.mock import MagicMock
        cr = ComplexityRouter(model_name="x", ctx=MagicMock(), derive_savings_baseline=False)
        add("litellm_complex", lambda p: cr.classify(p)[1])  # raw weighted score: high = complex
    except Exception as e:
        print("litellm skipped:", type(e).__name__, e)

json.dump(S, open(f"scores_{tag}.json", "w"))
print("updated", f"scores_{tag}.json")
