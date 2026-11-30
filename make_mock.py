"""SYNTHETIC data to smoke-test routers.py/analyze.py without any model. NOT real results."""
import json, numpy as np
rng = np.random.default_rng(1); tag = "mock"
with open(f"cache_{tag}.jsonl", "w") as f:
    for i in range(400):
        d = rng.beta(2, 2); task = ["gsm8k", "mmlu", "humaneval"][i % 3]
        fq = float(rng.random() < 0.97 - 0.1 * d); lq = float(rng.random() < 0.95 - 0.85 * d)
        tin = int(rng.integers(80, 300)); fo = int(200 + 800 * d + rng.integers(0, 100)); lo = int(150 + 400 * d)
        agree = float(np.clip(1 - d + rng.normal(0, .25), .25, 1)) if task != "humaneval" else None
        l = dict(text="", tin=tin, tout=lo, lat=2 + 6 * d, score=lq, lp=dict(mean=float(-0.1 - 0.8 * d + rng.normal(0, .25)), min=-3))
        if agree is not None: l["agree"] = round(agree * 4) / 4
        f.write(json.dumps(dict(id=f"{task}-{i}", task=task, prompt=("Q " * int(40 + 200 * d)) + f" digits {i} def" * (task == "humaneval"),
            f=dict(text="", tin=tin, tout=fo, lat=4 + 10 * d, score=fq), l=l)) + "\n")
