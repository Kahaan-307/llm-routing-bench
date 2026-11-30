"""Dataset loading, prompt formatting and automatic scoring (no LLM judge needed)."""
import random, re, subprocess, sys, tempfile, os

def _sample(ds, n, seed):
    idx = list(range(len(ds))); random.Random(seed).shuffle(idx)
    return [ds[i] for i in idx[:n]]

def load_all(n_per_task, seed=0, extra_jsonl=None):
    from datasets import load_dataset
    items = []
    g = _sample(load_dataset("openai/gsm8k", "main", split="test"), n_per_task["gsm8k"], seed)
    for i, r in enumerate(g):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        items.append(dict(id=f"gsm8k-{i}", task="gsm8k", gold=gold,
            prompt=r["question"] + "\n\nSolve step by step. End with a final line 'Answer: <number>'."))
    m = _sample(load_dataset("cais/mmlu", "all", split="test"), n_per_task["mmlu"], seed)
    for i, r in enumerate(m):
        opts = "\n".join(f"{L}. {c}" for L, c in zip("ABCD", r["choices"]))
        items.append(dict(id=f"mmlu-{i}", task="mmlu", gold="ABCD"[r["answer"]],
            prompt=f"{r['question']}\n{opts}\n\nThink briefly, then end with a final line 'Answer: <letter>'."))
    h = _sample(load_dataset("openai/openai_humaneval", split="test"), n_per_task["humaneval"], seed)
    for i, r in enumerate(h):
        items.append(dict(id=f"humaneval-{i}", task="humaneval", gold=None, test=r["test"], entry=r["entry_point"],
            humaneval_prompt=r["prompt"],
            prompt="Complete this Python function. Reply with one ```python code block containing the full function.\n\n" + r["prompt"]))
    if extra_jsonl and os.path.exists(extra_jsonl):   # your own workload: {"id","prompt","gold"} ; scored by exact match
        import json
        for r in map(json.loads, open(extra_jsonl)):
            items.append(dict(id="own-" + str(r["id"]), task="own", gold=r["gold"],
                              prompt=r["prompt"] + "\n\nEnd with a final line 'Answer: <your short answer>'."))
    return items

def _last_answer(text):
    m = re.findall(r"Answer:\s*\**\s*([^\n]+)", text, flags=re.I)
    return m[-1].strip(" *.$") if m else ""

def extract(item, text):
    a = _last_answer(text)
    if item["task"] == "gsm8k":
        n = re.findall(r"-?\d[\d,]*\.?\d*", a.replace(",", ""))
        return n[0] if n else ""
    if item["task"] == "mmlu":
        m = re.search(r"[ABCD]", a.upper()); return m.group(0) if m else ""
    return a

def score(item, text):
    if item["task"] == "gsm8k":
        try: return float(abs(float(extract(item, text)) - float(item["gold"])) < 1e-4)
        except ValueError: return 0.0
    if item["task"] in ("mmlu", "own"):
        return float(extract(item, text).strip().lower() == str(item["gold"]).strip().lower())
    if item["task"] == "humaneval":
        m = re.findall(r"```(?:python)?\n(.*?)```", text, flags=re.S)
        if not m: return 0.0
        prog = m[0] + "\n\n" + item["test"] + f"\n\ncheck({item['entry']})\n"
        fd, path = tempfile.mkstemp(suffix=".py")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as fh: fh.write(prog)   # utf-8: Windows default is cp1252
            return float(subprocess.run([sys.executable, path], capture_output=True, timeout=10).returncode == 0)
        except subprocess.TimeoutExpired: return 0.0
        finally:
            try: os.unlink(path)
            except OSError: pass
    return 0.0
