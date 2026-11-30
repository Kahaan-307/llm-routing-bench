"""STAGE 1. Run every prompt through BOTH models once and cache everything.
Because a router only chooses between two fixed answers, any router can then be evaluated offline by
replaying this cache -> threshold sweeps cost nothing extra.
Usage: python collect.py --local qwen3:8b [--cheap] [--own my_prompts.jsonl] [--limit 20]"""
import argparse, json, os, re
from concurrent.futures import ThreadPoolExecutor
import config as C, tasks, backends as B

ap = argparse.ArgumentParser()
ap.add_argument("--local", required=True); ap.add_argument("--cheap", action="store_true")
ap.add_argument("--own"); ap.add_argument("--limit", type=int); ap.add_argument("--workers", type=int, default=6)
a = ap.parse_args()
if a.cheap and C.FRONTIER_PROVIDER != "anthropic": ap.error("--cheap needs FRONTIER_PROVIDER = anthropic (paid); drop the flag")
items = tasks.load_all(C.N_PER_TASK, C.SEED, a.own)[: a.limit or None]
tag = a.local.replace(":", "_").replace("/", "_")
out_path = f"cache_{tag}.jsonl"
done = {json.loads(l)["id"] for l in open(out_path)} if os.path.exists(out_path) else set()

def run(it):
    rec = dict(id=it["id"], task=it["task"], prompt=it["prompt"])
    l = B.call_local(a.local, it["prompt"], C.LOCAL_BASE_URL, C.MAX_TOKENS)
    rec["l"] = dict(text=l[0], tin=l[1], tout=l[2], lat=l[3], score=tasks.score(it, l[0]), lp=l[4])
    if C.FRONTIER_PROVIDER == "gold":
        # No strong-model call: assume it is always correct; token/latency numbers are PROXIES (= local model's).
        rec["f"] = dict(text="[gold-assumed]", tin=l[1], tout=l[2], lat=l[3], score=1.0)
    else:
        f = B.call_frontier(it["prompt"], C.MAX_TOKENS)
        rec["f"] = dict(text=f[0], tin=f[1], tout=f[2], lat=f[3], score=tasks.score(it, f[0]))
    if it["task"] in ("gsm8k", "mmlu", "own"):      # self-consistency confidence signal
        ans = [tasks.extract(it, l[0])]
        for _ in range(C.CONF_SAMPLES):
            s = B.call_local(a.local, it["prompt"], C.LOCAL_BASE_URL, C.MAX_TOKENS, 0.7, logprobs=False)
            ans.append(tasks.extract(it, s[0]))
        rec["l"]["agree"] = ans.count(ans[0]) / len(ans)
    if a.cheap:   # paid Haiku baseline; only meaningful with the anthropic provider
        h = B.call_anthropic(C.CHEAP_HOSTED_MODEL, it["prompt"], C.MAX_TOKENS)
        rec["h"] = dict(text=h[0], tin=h[1], tout=h[2], lat=h[3], score=tasks.score(it, h[0]))
    return rec

todo = [i for i in items if i["id"] not in done]
print(f"{len(todo)} prompts to run ({len(done)} cached)")
with ThreadPoolExecutor(a.workers) as ex, open(out_path, "a") as fh:
    for n, rec in enumerate(ex.map(run, todo), 1):
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        if n % 10 == 0: print(n, "done")
