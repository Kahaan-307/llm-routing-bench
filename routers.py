"""STAGE 2. Compute a 'needs-frontier' score in [0,1] per prompt for each router (higher = send to frontier).
Learned routers are fit on the TRAIN split only. Writes scores_<tag>.json.
Usage: python routers.py --local qwen3:8b [--routellm]"""
import argparse, hashlib, json, re, time
import numpy as np
from sklearn.linear_model import LogisticRegression
import config as C

def split_of(i):  # deterministic train/test split
    return "train" if int(hashlib.md5(i.encode()).hexdigest(), 16) % 1000 < C.TRAIN_FRAC * 1000 else "test"

def pct_rank(x):
    x = np.asarray(x, float); return x.argsort().argsort() / max(len(x) - 1, 1)

ap = argparse.ArgumentParser(); ap.add_argument("--local", required=True); ap.add_argument("--routellm", action="store_true")
a = ap.parse_args(); tag = a.local.replace(":", "_").replace("/", "_")
R = [json.loads(l) for l in open(f"cache_{tag}.jsonl")]
ids = [r["id"] for r in R]; prompts = [r["prompt"] for r in R]
tr = np.array([split_of(i) == "train" for i in ids])
y = np.array([float(r["f"]["score"] > r["l"]["score"]) for r in R])   # 1 = frontier actually needed
out = {}

def add(name, s, overhead_ms=0.0, cascade=False):
    out[name] = dict(scores=dict(zip(ids, map(float, s))), overhead_ms=overhead_ms, cascade=cascade)

def fit(X, name, overhead_ms):
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
    add(name, clf.predict_proba(X)[:, 1], overhead_ms)

# 1. heuristic complexity router (stand-in for rule/complexity routers such as LiteLLM's complexity_router)
def feats(p):
    return [np.log1p(len(p)), len(re.findall(r"\d", p)) / 50, float("def " in p or "```" in p),
            float(bool(re.search(r"prove|derive|why|explain|compare|step", p, re.I))), p.count("\n") / 10]
t = time.time(); X = np.array([feats(p) for p in prompts]); fit(X, "heuristic_lr", (time.time() - t) * 1000 / len(R))

# 2. embedding router (kNN/LR on sentence embeddings -> semantic-router style)
try:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-small-en-v1.5"); t = time.time()
    E = m.encode(prompts, normalize_embeddings=True, batch_size=32)
    fit(E, "embed_lr", (time.time() - t) * 1000 / len(R))
except Exception as e: print("embed router skipped:", e)

# 3. cascades: local answers first; escalate when local is unsure (cost: local always, frontier on escalation)
lp = np.array([(r["l"].get("lp") or {}).get("mean", np.nan) for r in R])
if not np.isnan(lp).all():
    add("cascade_logprob", pct_rank(-np.nan_to_num(lp, nan=np.nanmin(lp))), 0.0, cascade=True)
ag = np.array([r["l"].get("agree", np.nan) for r in R])
base = pct_rank(-np.nan_to_num(lp, nan=0.0)) if not np.isnan(lp).all() else np.zeros(len(R))
add("cascade_agree", np.where(np.isnan(ag), base, 0.7 * (1 - np.nan_to_num(ag)) + 0.3 * base), 0.0, cascade=True)

# 4. RouteLLM matrix-factorisation router (pretrained; scores = P(strong wins)). Needs OPENAI_API_KEY for its embeddings.
if a.routellm:
    try:
        import pandas as pd
        from routellm.controller import Controller
        c = Controller(routers=["mf"], strong_model="gpt-4-1106-preview", weak_model="ollama_chat/" + a.local)
        t = time.time(); s = c.batch_calculate_win_rate(prompts=pd.Series(prompts), router="mf")
        add("routellm_mf", np.asarray(s), (time.time() - t) * 1000 / len(R))
    except Exception as e: print("RouteLLM skipped:", e)

json.dump(dict(split={i: split_of(i) for i in ids}, routers=out), open(f"scores_{tag}.json", "w"))
print("routers:", list(out))
