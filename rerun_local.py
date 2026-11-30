"""Re-run ONLY the local model on an existing cache with thinking properly OFF (no strong-model / Groq calls).
The strong-model answers are copied from the source cache, so the comparison stays paired.
Thinking is disabled with Ollama's reasoning_effort="none" (OpenAI-compatible endpoint), NOT the /no_think suffix,
and the output cap is raised (default 4096) so long answers are not cut off.

Usage (from your routing_bench folder, Ollama running):
    python rerun_local.py --local qwen3:8b --seed 0 --out nothink_A
    cd nothink_A
    python routers.py --local qwen3:8b
    python ext_packaged.py --local qwen3:8b        # optional, packaged routers
    python analyze.py --local qwen3:8b
--seed must be the SEED the source cache was collected with (0 = original run, 1 = confirmation run).
"""
import argparse, json, os, re, shutil, statistics, time
from concurrent.futures import ThreadPoolExecutor
import config as C, tasks

ap = argparse.ArgumentParser()
ap.add_argument("--local", required=True); ap.add_argument("--seed", type=int, default=C.SEED)
ap.add_argument("--src", default=".", help="folder holding the original cache_<tag>.jsonl")
ap.add_argument("--out", default="nothink"); ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--workers", type=int, default=1); ap.add_argument("--limit", type=int)
a = ap.parse_args()
tag = a.local.replace(":", "_").replace("/", "_")
src = [json.loads(l) for l in open(os.path.join(a.src, f"cache_{tag}.jsonl"), encoding="utf-8")][: a.limit or None]
items = {it["id"]: it for it in tasks.load_all(C.N_PER_TASK, a.seed, None)}
missing = [r["id"] for r in src if r["id"] not in items]
if missing:
    raise SystemExit(f"STOP: {len(missing)} cached ids not found with --seed {a.seed} (e.g. {missing[:3]}). Use the seed that cache was collected with.")

os.makedirs(a.out, exist_ok=True)
for f in ["config.py", "tasks.py", "backends.py", "routers.py", "analyze.py", "ext_packaged.py"]:
    if os.path.exists(f): shutil.copy(f, a.out)
out_path = os.path.join(a.out, f"cache_{tag}.jsonl")
done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8")} if os.path.exists(out_path) else set()

from openai import OpenAI
client = OpenAI(base_url=C.LOCAL_BASE_URL, api_key="local")
def strip_think(t): return re.sub(r"<think>.*?</think>", "", t or "", flags=re.S).strip()

def call(prompt, temperature, logprobs):
    kw = dict(model=a.local, max_tokens=a.max_tokens, temperature=temperature,
              messages=[{"role": "user", "content": prompt}], extra_body={"reasoning_effort": "none"})
    t = time.time()
    try:
        r = client.chat.completions.create(logprobs=True, **kw) if logprobs else client.chat.completions.create(**kw)
    except Exception:
        r = client.chat.completions.create(**kw)
    ch = r.choices[0]; lp = None
    if logprobs and getattr(ch, "logprobs", None) and ch.logprobs.content:
        v = [x.logprob for x in ch.logprobs.content]; lp = dict(mean=statistics.fmean(v), min=min(v))
    raw = ch.message.content or ""
    return strip_think(raw), r.usage.prompt_tokens, r.usage.completion_tokens, time.time() - t, lp, ("<think>" in raw)

def run(old):
    it = items[old["id"]]
    l = call(it["prompt"], 0.0, True)
    rec = dict(id=old["id"], task=old["task"], prompt=old["prompt"], f=old["f"],
               l=dict(text=l[0], tin=l[1], tout=l[2], lat=l[3], score=tasks.score(it, l[0]), lp=l[4], think_seen=l[5]))
    if it["task"] in ("gsm8k", "mmlu", "own"):
        ans = [tasks.extract(it, l[0])]
        for _ in range(C.CONF_SAMPLES):
            ans.append(tasks.extract(it, call(it["prompt"], 0.7, False)[0]))
        rec["l"]["agree"] = ans.count(ans[0]) / len(ans)
    return rec

todo = [r for r in src if r["id"] not in done]
print(f"{len(todo)} prompts to re-run locally ({len(done)} already done); strong answers reused, no Groq calls")
with ThreadPoolExecutor(a.workers) as ex, open(out_path, "a", encoding="utf-8") as fh:
    for n, rec in enumerate(ex.map(run, todo), 1):
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        if n % 10 == 0: print(n, "done")

new = [json.loads(l) for l in open(out_path, encoding="utf-8")]
old = {r["id"]: r for r in src}
capped = lambda rs, cap: sum(r["l"]["tout"] >= cap for r in rs)
print("\n=== before -> after (same prompts) ===")
print(f"local accuracy      {statistics.fmean(old[r['id']]['l']['score'] for r in new):.3f} -> {statistics.fmean(r['l']['score'] for r in new):.3f}")
print(f"hit output cap      {capped([old[r['id']] for r in new], C.MAX_TOKENS)} -> {capped(new, a.max_tokens)}  (of {len(new)})")
print(f"<think> still seen  {sum(r['l'].get('think_seen', False) for r in new)}  (should be 0; if not, thinking was NOT disabled)")
print(f"mean local latency  {statistics.fmean(old[r['id']]['l']['lat'] for r in new):.1f}s -> {statistics.fmean(r['l']['lat'] for r in new):.1f}s")
