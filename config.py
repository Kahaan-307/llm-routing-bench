"""Central config. Edit models/prices here. Prices = USD per 1M tokens (verified Nov 2026, re-check before publishing)."""
# ---- "Strong model" (the ceiling) - choose ONE provider mode -------------------------------------------
#  "anthropic"     paid Claude API (needs ANTHROPIC_API_KEY)
#  "openai_compat" any OpenAI-style endpoint, incl. FREE tiers (Google AI Studio, Groq, OpenRouter :free)
#  "gold"          NO strong-model calls at all: assumes the strong model answers every prompt correctly
FRONTIER_PROVIDER = "openai_compat"          # setting used in the study (Groq free tier)
FRONTIER_MODEL = "openai/gpt-oss-120b"        # for openai_compat: copy the exact model ID from the provider's model list
FRONTIER_BASE_URL = "https://api.groq.com/openai/v1"  # e.g. "https://generativelanguage.googleapis.com/v1beta/openai/" (Gemini),
                                              #      "https://api.groq.com/openai/v1" (Groq), "https://openrouter.ai/api/v1"
FRONTIER_KEY_ENV = "GROQ_API_KEY"             # name of the env var (never put the key itself here) holding the key (e.g. GEMINI_API_KEY / GROQ_API_KEY)
FRONTIER_EXTRA_BODY = {}                      # optional provider-specific params, e.g. {"reasoning_effort": "low"} for Groq gpt-oss
FRONTIER_MIN_INTERVAL_S = 8.0                 # free tiers: 60 x avg tokens per call / tokens-per-minute limit x 1.2
# Price used ONLY to convert tokens to dollars. For free providers this is a REFERENCE price (what the same
# tokens would cost on a paid frontier model) - tokens are the real metric, dollars are "equivalent cost".
FRONTIER_PRICE = {"in": 2.00, "out": 10.00}
CHEAP_HOSTED_MODEL = "claude-haiku-5-5"       # extra baseline: is local even needed?
CHEAP_HOSTED_PRICE = {"in": 0.10, "out": 0.50}

# Local models served by Ollama's OpenAI-compatible endpoint (or vLLM / llama.cpp server).
LOCAL_BASE_URL = "http://localhost:11434/v1"
# 8 GB VRAM picks (Q4): qwen3:8b ~5-6GB, llama3.1:8b ~5GB, qwen3.5:9b ~7GB (tight). 12-14B models will NOT fit.
LOCAL_MODELS = ["qwen3:8b", "llama3.1:8b"]
# Soft switch appended to prompts to turn off "thinking" (Qwen3 supports /no_think). Remove to allow thinking.
NO_THINK_SUFFIX = {"qwen3:": " /no_think"}
LOCAL_PRICE = {"in": 0.0, "out": 0.0}         # marginal $; add amortised hardware/electricity if desired

N_PER_TASK = {"gsm8k": 120, "mmlu": 120, "humaneval": 60}   # 300 prompts (+ your own); raise if time allows
SEED = 0
TRAIN_FRAC = 0.4          # share of prompts used to fit learned routers (rest = test)
QUALITY_TARGET = 0.95     # "frontier-level" = >=95% of all-frontier score
MAX_TOKENS = 2048
CONF_SAMPLES = 3          # extra local samples for self-consistency confidence
