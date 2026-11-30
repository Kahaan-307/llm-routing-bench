# llm-routing-bench

**When is a small local model good enough?** A benchmark of prompt routing between 8B models running on an 8 GB consumer GPU and a 120B open-weight model.

Each prompt is answered once by both models and cached. Every router and threshold is then evaluated offline on the same answers, so comparing routers costs nothing extra.

📄 Report: [`paper/Bhatt_routing_report.pdf`](paper/Bhatt_routing_report.pdf)

## Setup

| | |
|---|---|
| Local models | Qwen3 8B, Llama 3.1 8B (Ollama, default 4-bit builds, RTX 4070 8 GB) |
| Strong model | `openai/gpt-oss-120b` via Groq's free tier |
| Data | GSM8K, MMLU, HumanEval: 120 / 120 / 60 prompts per run, scored automatically (no LLM judge) |
| Runs | Run A (seed 0): both local models on the same 300 prompts. Run B (seed 1): fresh sample, Qwen3 8B |
| Routers | `cascade_agree`, `cascade_logprob`, `heuristic_lr`, `embed_lr`, RouteLLM BERT router, LiteLLM complexity scorer, and the combined `guard+agree` recipe |

## Main results

Cut-off chosen by nested 5-fold cross-validation over all 300 prompts per run (20 repeats). "Kept" is the share of the strong model's quality retained; the lower bound (LB) is a one-sided 95% bootstrap bound. "Saved" is strong-model tokens avoided.

| Router (calibration target) | Run A · Qwen3 8B | Run B · Qwen3 8B | Run A · Llama 3.1 8B |
|---|---|---|---|
| **guard+agree (97%)** | 97.7% (LB 95.1), **66.6% saved**, 21% escalated | 97.9% (LB 96.0), **71.0% saved**, 19% escalated | 97.0% (LB 94.9), 51.7% saved, 48% escalated |
| cascade_agree (97%) | 97.1% (LB 95.3), 41.3% saved | 97.2% (LB 95.2), 54.0% saved | 97.0% (LB 94.9), 51.7% saved |
| cascade_agree (95%) | 94.7%, 58.7% saved | 95.2%, 64.3% saved | 95.1%, 63.6% saved |
| heuristic_lr (95%) | 95.2%, 46.1% saved | 95.3%, 48.6% saved | 95.2%, 40.0% saved |
| RouteLLM BERT (95%) | 95.0%, 25.8% saved | – | 95.0%, 33.5% saved |
| LiteLLM complexity (95%) | 98.8%, 4.6% saved | – | 96.1%, 37.8% saved |

Takeaways:

- **Answer-agreement cascades work best.** The local model answers, is sampled three more times, and the prompt escalates only when the answers disagree. This beat every router that decides from the prompt alone.
- **Escalate truncated outputs first.** Qwen3 8B hit the 2,048-token cap on about 1 in 6 prompts, mostly HumanEval, even with `/no_think`. Escalating those first (`guard+agree`) is the best setting found for Qwen. Llama almost never truncates, so for Llama it changes nothing.
- **Off-the-shelf routers transferred poorly** to this task mix. The RouteLLM BERT router did about as well as random selection.
- **Choose cut-offs on held-out data.** My first analysis picked the operating point on the test split and overstated savings by about ten points.

Full numbers are in `results/robust_output.txt`, and per-run tables and curves are in `results/run_A` and `results/run_B`.

## Repository layout

```
config.py          models, endpoints, prompt counts, seeds (edit here)
tasks.py           loads GSM8K / MMLU / HumanEval, extracts and scores answers
backends.py        calls to the local (Ollama) and strong (OpenAI-compatible) models
collect.py         answers every prompt with both models -> data/<run>/cache_<model>.jsonl
routers.py         scores every prompt with each router -> scores_<model>.json
ext_packaged.py    adds RouteLLM BERT and LiteLLM complexity scores (local, free)
analyze.py         test-split tables and cost-quality curves
robust.py          nested cross-validation, cross-run transfer, noise and energy analysis
rerun_local.py     re-runs only the local model (e.g. thinking disabled), reusing strong answers
diag_frontier.py   one test request to the strong model, prints status and headers
make_mock.py       synthetic cache for testing the pipeline without any model
data/              cached answers and router scores for runs A and B
results/           result tables, curves and the robust-analysis output
paper/             report PDF and figure script
```

## Reproduce the analysis (no model calls)

Everything in the report can be regenerated from the cached answers.

```bash
pip install -r requirements.txt

# Robust analysis: nested CV, transfer, combined recipe, noise, energy
python robust.py --cache qwenA=data/run_A/cache_qwen3_8b.jsonl \
                 --cache qwenB=data/run_B/cache_qwen3_8b.jsonl \
                 --cache llamaA=data/run_A/cache_llama3.1_8b.jsonl \
                 --scores qwenA=data/run_A/scores_qwen3_8b.json \
                 --scores llamaA=data/run_A/scores_llama3.1_8b.json

# Test-split tables and curves for one run (writes into the current folder)
cd data/run_A
python ../../analyze.py --local qwen3:8b

# Figures used in the report
python paper/make_figures.py
```

On Windows PowerShell, put the `robust.py` command on one line (or use a backtick `` ` `` instead of `\`).

## Run your own experiment

1. Install [Ollama](https://ollama.com) and pull the local models: `ollama pull qwen3:8b` and `ollama pull llama3.1:8b`.
2. Get a free Groq API key and store it in an environment variable. Never put the key in `config.py`:
   - PowerShell: `$env:GROQ_API_KEY = "..."`
   - bash: `export GROQ_API_KEY=...`
3. Check the connection: `python diag_frontier.py`
4. Collect answers (resumable; Ctrl+C is safe): `python collect.py --local qwen3:8b`
5. Score with the routers: `python routers.py --local qwen3:8b`, then optionally `python ext_packaged.py --local qwen3:8b`
6. Analyse: `python analyze.py --local qwen3:8b`, and `robust.py` as above.

Free tiers limit tokens per minute. Set `FRONTIER_MIN_INTERVAL_S` in `config.py` to roughly `60 × average tokens per call ÷ tokens-per-minute limit × 1.2`.

To try another strong model, change `FRONTIER_MODEL`, `FRONTIER_BASE_URL` and `FRONTIER_KEY_ENV` in `config.py` (any OpenAI-compatible endpoint works) and re-run `collect.py`.

## Limitations

- One strong model, open-weight rather than proprietary. "Frontier-level" here means at least 95% of gpt-oss-120b's score.
- Short, automatically checkable tasks only; no open-ended chat.
- 300 prompts per run, so confidence intervals are about ±3 points.
- Qwen3 8B's truncation is a configuration issue (`/no_think` did not stop long reasoning). `rerun_local.py` re-runs it with thinking disabled through Ollama's own option.
- The packaged routers were used as shipped, without retraining, and were scored on run A only.

## Citation

```
@techreport{bhatt2026routing,
  author = {Kahaan Bhatt},
  title  = {When Is a Small Local Model Good Enough? Cost-Aware Routing Between 8B Local Models and a 120B Open-Weight Model},
  year   = {2026},
  url    = {https://github.com/Kahaan-307/llm-routing-bench}
}
```

## License

MIT. The cached data contains prompts from GSM8K (MIT), MMLU (MIT) and HumanEval (MIT), and model outputs.
