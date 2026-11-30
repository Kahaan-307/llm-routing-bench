"""STAGE 3. Replay cache + router scores on the TEST split -> cost/quality curves, token savings, report tables.
Usage: python analyze.py --local qwen3:8b"""
import argparse, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config as C

ap = argparse.ArgumentParser(); ap.add_argument("--local", required=True)
ap.add_argument("--fix-from", help="results CSV from the ORIGINAL run: reuse its chosen frontier share per router (confirmation run)")
a = ap.parse_args()
tag = a.local.replace(":", "_").replace("/", "_")
S = json.load(open(f"scores_{tag}.json")); split = S["split"]
R = [json.loads(l) for l in open(f"cache_{tag}.jsonl")]
R = [r for r in R if split[r["id"]] == "test"]; n = len(R)
fs = np.array([r["f"]["score"] for r in R]); ls = np.array([r["l"]["score"] for r in R])
fin = np.array([r["f"]["tin"] for r in R]); fout = np.array([r["f"]["tout"] for r in R])
fl = np.array([r["f"]["lat"] for r in R]); ll = np.array([r["l"]["lat"] for r in R])
fc = (fin * C.FRONTIER_PRICE["in"] + fout * C.FRONTIER_PRICE["out"]) / 1e6
has_h = all("h" in r for r in R)
if has_h:
    hs = np.array([r["h"]["score"] for r in R])
    hc = np.array([(r["h"]["tin"] * C.CHEAP_HOSTED_PRICE["in"] + r["h"]["tout"] * C.CHEAP_HOSTED_PRICE["out"]) / 1e6 for r in R])
base_q, base_c, base_in, base_out = fs.mean(), fc.sum(), fin.sum(), fout.sum()

def evaluate(to_f, cascade, overhead_ms=0.0):
    """to_f: bool mask of prompts sent to the frontier."""
    q = np.where(to_f, fs, ls).mean()
    cost = fc[to_f].sum()
    lat = np.where(to_f, fl + (ll if cascade else 0), ll).mean() + overhead_ms / 1000
    return dict(frac_frontier=to_f.mean(), quality=q, retention=q / base_q, cost=cost,
                cost_saving=1 - cost / base_c, in_tok_saving=1 - fin[to_f].sum() / base_in,
                out_tok_saving=1 - fout[to_f].sum() / base_out, latency_s=lat)

fracs = np.round(np.arange(0, 1.0001, 0.05), 2); rng = np.random.default_rng(0)
def curve(score, cascade, overhead):
    order = np.argsort(-score, kind="stable"); rows = []
    for f in fracs:
        m = np.zeros(n, bool); m[order[: int(round(f * n))]] = True
        rows.append(evaluate(m, cascade, overhead))
    return pd.DataFrame(rows)

curves = {}
for name, d in S["routers"].items():
    curves[name] = curve(np.array([d["scores"][r["id"]] for r in R]), d["cascade"], d["overhead_ms"])
curves["oracle"] = curve(fs - ls + rng.uniform(0, 1e-6, n), False, 0)          # unreachable upper bound
rand = [curve(rng.random(n), False, 0) for _ in range(200)]
curves["random"] = sum(rand) / len(rand)
curves["all_local(floor)"] = pd.DataFrame([evaluate(np.zeros(n, bool), False)])
curves["all_frontier(ceiling)"] = pd.DataFrame([evaluate(np.ones(n, bool), False)])

def boot_lb(score, cascade, f, B=1000):
    order = np.argsort(-score, kind="stable"); m = np.zeros(n, bool); m[order[: int(round(f * n))]] = True
    qs = np.where(m, fs, ls); r = []
    for _ in range(B):
        i = rng.integers(0, n, n); r.append(qs[i].mean() / max(fs[i].mean(), 1e-9))
    return float(np.percentile(r, 5))

fixmap = dict(pd.read_csv(a.fix_from)[["router", "frac_frontier"]].values) if a.fix_from else {}
rows = []
for name, df in curves.items():
    if len(df) == 1: g = df.iloc[0]; lb = np.nan
    else:
        if name in fixmap:                                 # confirmation: operating point FIXED from the original run
            g = df.iloc[int(np.abs(df.frac_frontier.values - fixmap[name]).argmin())]
        else:
            ok = df[df.retention >= C.QUALITY_TARGET]
            g = ok.iloc[0] if len(ok) else df.iloc[-1]       # lowest frontier share that reaches target
        d = S["routers"].get(name)
        lb = boot_lb(np.array([d["scores"][r["id"]] for r in R]), d["cascade"], g.frac_frontier) if d else np.nan
    rows.append(dict(router=name, frac_frontier=g.frac_frontier, retention=g.retention, retention_p5=lb,
                     cost_saving=g.cost_saving, in_tok_saving=g.in_tok_saving, out_tok_saving=g.out_tok_saving,
                     latency_s=g.latency_s, reached_target=bool(g.retention >= C.QUALITY_TARGET)))
tab = pd.DataFrame(rows).sort_values(["reached_target", "cost_saving"], ascending=False)
tab.to_csv(f"results_{tag}.csv", index=False)
extra = (f"\nCONFIRMATION RUN: frontier share per router FIXED from {a.fix_from}.\n" if a.fix_from else "")
if has_h:
    extra += (f"\nCheap hosted baseline (Haiku 5.5, always): retention {hs.mean()/base_q:.1%}, "
             f"cost saving {1-hc.sum()/base_c:.1%} (this is the bar a local setup must beat on cost).\n")
open(f"results_{tag}.md", "w").write(
    f"# Results ({tag}, n_test={n}, target retention >= {C.QUALITY_TARGET:.0%})\n\n"
    f"All-frontier quality {base_q:.3f}; all-local quality {ls.mean():.3f} ({ls.mean()/base_q:.1%} of frontier).\n"
    f"Frontier cost for the test set: ${base_c:.3f}; tokens in/out {int(base_in)}/{int(base_out)}.\n{extra}\n"
    + tab.to_markdown(index=False, floatfmt=".3f"))

plt.figure(figsize=(7, 4.5))
for name, df in curves.items():
    if len(df) == 1:
        plt.scatter(df.cost_saving, df.retention, marker="s", label=name, zorder=5)
    else:
        plt.plot(df.cost_saving, df.retention, label=name, ls=":" if name in ("random", "oracle") else "-")
plt.axhline(C.QUALITY_TARGET, color="gray", lw=.8, ls="--")
plt.xlabel("Frontier cost saving vs all-frontier"); plt.ylabel("Quality retention vs all-frontier")
plt.title(f"Cost-quality curves: {C.FRONTIER_MODEL} (strong) + {a.local} (local)", fontsize=9); plt.legend(fontsize=7); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(f"curves_{tag}.png", dpi=160); print(open(f"results_{tag}.md").read())
