"""Offline robustness analysis on existing caches -- NO model calls. Tightens the main limitations:
  1. uses ALL prompts (not just the 60% test split): training-free routers are scored on every prompt,
     the learned heuristic router uses out-of-fold (5-fold) predictions;
  2. picks the cut-off WITHOUT looking at the evaluated prompts (nested 5-fold, repeated 20x) and with a safety margin;
  3. cross-run transfer: cut-off chosen on one run, applied unchanged to the other;
  4. strong-model noise: retention re-computed against a second, independent strong-model run;
  5. local cost: GPU energy estimate from the cached local latencies.
Usage: python robust.py --cache qwenA=cacheA.jsonl --cache qwenB=cacheB.jsonl --cache llamaA=cacheL.jsonl
                        [--scores qwenA=scores_qwen3_8b.json ...]   (adds packaged, training-free routers)"""
import argparse, json, re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ap = argparse.ArgumentParser()
ap.add_argument("--cache", action="append", required=True); ap.add_argument("--scores", action="append", default=[])
ap.add_argument("--price-in", type=float, default=2.0); ap.add_argument("--price-out", type=float, default=10.0)
ap.add_argument("--cap", type=int, default=2048, help="local output cap used at collection (guard = hit the cap)")
ap.add_argument("--gpu-watts", type=float, default=200); ap.add_argument("--kwh-usd", type=float, default=0.10)
a = ap.parse_args()
PACKAGED = ("routellm_bert", "litellm_complex")
GRID = np.round(np.arange(0, 1.0001, .05), 2)
rng = np.random.default_rng(0)

def load(path): return [json.loads(l) for l in open(path, encoding="utf-8")]
def pct_rank(x): x = np.asarray(x, float); return x.argsort().argsort() / max(len(x) - 1, 1)
def feats(p):
    return [np.log1p(len(p)), len(re.findall(r"\d", p)) / 50, float("def " in p or "```" in p),
            float(bool(re.search(r"prove|derive|why|explain|compare|step", p, re.I))), p.count("\n") / 10]

class DS:
    def __init__(s, R, pk=None):
        s.R = R; s.n = len(R); s.ids = [r["id"] for r in R]; s.task = np.array([r["task"] for r in R])
        s.fs = np.array([r["f"]["score"] for r in R], float); s.ls = np.array([r["l"]["score"] for r in R], float)
        s.tok = np.array([r["f"]["tin"] + r["f"]["tout"] for r in R], float)
        s.cost = np.array([(r["f"]["tin"] * a.price_in + r["f"]["tout"] * a.price_out) / 1e6 for r in R])
        s.y = (s.fs > s.ls).astype(int)
        lp = np.array([(r["l"].get("lp") or {}).get("mean", np.nan) for r in R])
        ag = np.array([r["l"].get("agree", np.nan) for r in R])
        base = pct_rank(-np.nan_to_num(lp, nan=np.nanmin(lp)))
        s.sig = {"cascade_agree": np.where(np.isnan(ag), base, 0.7 * (1 - np.nan_to_num(ag)) + 0.3 * base),
                 "cascade_logprob": base}
        s.guard = np.array([r["l"]["tout"] >= a.cap or not r["l"]["text"].strip() for r in R])
        s.sig["guard+agree"] = s.sig["cascade_agree"] + 2.0 * s.guard   # truncated/empty outputs always escalate first
        s.X = np.array([feats(r["prompt"]) for r in R])
        s.sig["heuristic_lr"] = s.oof()
        for k in PACKAGED:
            if pk and k in pk: s.sig[k] = np.array([pk[k]["scores"][i] for i in s.ids])
    def oof(s, seed=0):
        p = np.zeros(s.n)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(s.X, s.y):
            p[te] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(s.X[tr], s.y[tr]).predict_proba(s.X[te])[:, 1]
        return p
    def metrics(s, m, idx=None):
        i = np.arange(s.n) if idx is None else idx
        q = np.where(m, s.fs, s.ls)[i]
        return dict(share=m[i].mean(), ret=q.mean() / s.fs[i].mean(), tok=1 - s.tok[i][m[i]].sum() / s.tok[i].sum(),
                    cost=1 - s.cost[i][m[i]].sum() / s.cost[i].sum())

def top(score, f, idx):
    m = np.zeros(len(score), bool); k = int(round(f * len(idx)))
    m[idx[np.argsort(-score[idx], kind="stable")[:k]]] = True; return m
def choose_thr(d, score, idx, target):
    """smallest share (5% grid) on idx reaching target -> return the score threshold"""
    for f in GRID:
        if f == 0: continue
        m = top(score, f, idx)
        if np.where(m, d.fs, d.ls)[idx].mean() / d.fs[idx].mean() >= target:
            return np.min(score[m]) if m.any() else np.inf
    return -np.inf
def ci(vals): return np.percentile(vals, [2.5, 97.5])
def boot(d, m, B=2000):
    r = np.random.default_rng(1); out = {k: [] for k in ("ret", "tok")}
    for _ in range(B):
        i = r.integers(0, d.n, d.n); x = d.metrics(m, i); out["ret"].append(x["ret"]); out["tok"].append(x["tok"])
    return {k: ci(v) for k, v in out.items()}, np.percentile(out["ret"], 5)

pk = {k: json.load(open(v))["routers"] for k, v in (s.split("=", 1) for s in a.scores)}
data = {k: DS(load(v), pk.get(k)) for k, v in (s.split("=", 1) for s in a.cache)}

print("\n=== 1+2. ALL prompts, nested cut-off (chosen on 4/5, applied to 1/5; 20 repeats) ===")
for name, d in data.items():
    print(f"\n[{name}] n={d.n}  strong {d.fs.mean():.3f}  all-local {d.ls.mean():.3f} ({d.ls.mean()/d.fs.mean():.1%})")
    for target in (0.95, 0.97):
        print(f"  calibration target {target:.0%}:")
        for rn, sc in d.sig.items():
            res = []; lbs = []
            for rep in range(20):
                m = np.zeros(d.n, bool)
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(d.X, d.y):
                    t = choose_thr(d, sc, tr, target); m[te] = sc[te] >= t
                res.append(d.metrics(m)); lbs.append(boot(d, m, 400)[1])
            avg = {k: np.mean([x[k] for x in res]) for k in res[0]}
            print(f"    {rn:16s} share {avg['share']:.1%}  retention {avg['ret']:.1%}  lb5 {np.mean(lbs):.1%}  tokens saved {avg['tok']:.1%}  "
                  f"(range over 20 fold splits: retention {min(x['ret'] for x in res):.1%}-{max(x['ret'] for x in res):.1%})")

print("\n=== guard only (escalate outputs that hit the cap or are empty; no threshold) ===")
for name, d in data.items():
    x = d.metrics(d.guard); (cr, p5) = boot(d, d.guard)
    print(f"  [{name}] guarded {d.guard.sum()} ({x['share']:.1%})  retention {x['ret']:.1%} lb5 {p5:.1%}  tokens saved {x['tok']:.1%}")

print("\n=== fixed escalation share, ALL prompts (bootstrap 95% CI, one-sided 5% lower bound) ===")
for name, d in data.items():
    for rn in ("cascade_agree",):
        for f in (.2, .3, .4):
            m = top(d.sig[rn], f, np.arange(d.n)); x = d.metrics(m); (cr, p5) = boot(d, m)
            print(f"  [{name}] {rn} {f:.0%}: retention {x['ret']:.1%} [{cr['ret'][0]:.1%}, {cr['ret'][1]:.1%}] lb5 {p5:.1%}  tokens saved {x['tok']:.1%}")

keys = list(data)
if len(keys) >= 2:
    print("\n=== 3. cross-run transfer (cut-off chosen on all of one run, applied unchanged to another) ===")
    for src in keys:
        for dst in keys:
            if src == dst or src[:4] != dst[:4]: continue          # same local model only
            S, D = data[src], data[dst]
            for rn in ("cascade_agree", "guard+agree", "cascade_logprob", "heuristic_lr"):
                if rn == "heuristic_lr":   # train on all of src, predict dst
                    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(S.X, S.y)
                    ss, ds_ = clf.predict_proba(S.X)[:, 1], clf.predict_proba(D.X)[:, 1]
                else: ss, ds_ = S.sig[rn], D.sig[rn]
                for target in (0.95, 0.97):
                    t = choose_thr(S, ss, np.arange(S.n), target); m = ds_ >= t; x = D.metrics(m); (cr, p5) = boot(D, m)
                    print(f"  {src}->{dst} {rn:16s} target {target:.0%}: share {x['share']:.1%} retention {x['ret']:.1%} lb5 {p5:.1%} tokens saved {x['tok']:.1%}")

print("\n=== 4. strong-model noise: same prompts, two independent strong runs ===")
for k1 in keys:
    for k2 in keys:
        if k1 >= k2: continue
        A, B = data[k1], data[k2]          # match on prompt TEXT (ids restart per sample/seed)
        pa = {r["prompt"]: j for j, r in enumerate(A.R)}; pb = {r["prompt"]: j for j, r in enumerate(B.R)}
        common = sorted(set(pa) & set(pb))
        if len(common) < 50: print(f"  {k1} vs {k2}: only {len(common)} shared prompts, skipped"); continue
        ia = np.array([pa[c] for c in common]); ib = np.array([pb[c] for c in common])
        agree = (A.fs[ia] == B.fs[ib]).mean()
        print(f"  {k1} vs {k2}: {len(common)} shared prompts, strong scores agree {agree:.1%}, strong acc {A.fs[ia].mean():.3f} vs {B.fs[ib].mean():.3f}")
        for D, idx, other, oidx, nm in ((A, ia, B, ib, k1), (B, ib, A, ia, k2)):
            m = top(D.sig["cascade_agree"], .3, np.arange(D.n))[idx]
            q = np.where(m, D.fs[idx], D.ls[idx]).mean()
            q2 = np.where(m, other.fs[oidx], D.ls[idx]).mean()
            print(f"    {nm} cascade_agree 30%: retention vs own strong run {q/D.fs[idx].mean():.1%}; "
                  f"vs the other strong run {q2/other.fs[oidx].mean():.1%}; vs mean of both {(q+q2)/2/((D.fs[idx].mean()+other.fs[oidx].mean())/2):.1%}")

print(f"\n=== 5. local cost (UPPER BOUND: latency is wall time per request)  (GPU {a.gpu_watts:.0f} W, ${a.kwh_usd}/kWh; extra samples assumed as long as the main answer) ===")
for name, d in data.items():
    lat = np.array([r["l"]["lat"] for r in d.R]); extra = np.array([3 if "agree" in r["l"] else 0 for r in d.R])
    sec_casc = (lat * (1 + extra)).sum(); sec_pre = lat.sum()
    kwh = lambda s: s * a.gpu_watts / 3.6e6
    m = top(d.sig["cascade_agree"], .2 if "qwen" in name else .3, np.arange(d.n))
    saved = d.cost.sum() - d.cost[m].sum()
    print(f"  [{name}] per 1,000 prompts: local GPU time {sec_casc/d.n*1000/3600:.1f} h with cascade_agree samples ({sec_pre/d.n*1000/3600:.1f} h single answer) "
          f"= {kwh(sec_casc)/d.n*1000:.2f} kWh = ${kwh(sec_casc)/d.n*1000*a.kwh_usd:.2f}; strong-model spend avoided at reference price ${saved/d.n*1000:.2f}")
