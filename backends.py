"""Thin wrappers returning (text, in_tokens, out_tokens, latency_s, logprob_stats)."""
import re, time, statistics
import config as C

def _strip_think(t): return re.sub(r"<think>.*?</think>", "", t or "", flags=re.S).strip()

def call_anthropic(model, prompt, max_tokens=2048):
    import anthropic
    c = anthropic.Anthropic()                      # needs ANTHROPIC_API_KEY
    t = time.time()
    r = c.messages.create(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in r.content if b.type == "text")
    return text, r.usage.input_tokens, r.usage.output_tokens, time.time() - t, None

def call_local(model, prompt, base_url, max_tokens=2048, temperature=0.0, logprobs=True):
    from openai import OpenAI
    c = OpenAI(base_url=base_url, api_key="local")
    t = time.time()
    for k, suf in C.NO_THINK_SUFFIX.items():
        if model.startswith(k): prompt = prompt + suf
    kw = dict(model=model, max_tokens=max_tokens, temperature=temperature,
              messages=[{"role": "user", "content": prompt}])
    try:
        r = c.chat.completions.create(logprobs=logprobs, **kw) if logprobs else c.chat.completions.create(**kw)
    except Exception:                              # server without logprob support
        r = c.chat.completions.create(**kw); logprobs = False
    ch = r.choices[0]; lp = None
    if logprobs and getattr(ch, "logprobs", None) and ch.logprobs.content:
        v = [x.logprob for x in ch.logprobs.content]
        lp = dict(mean=statistics.fmean(v), min=min(v))
    u = r.usage
    return _strip_think(ch.message.content), u.prompt_tokens, u.completion_tokens, time.time() - t, lp


_last_call = [0.0]
def call_frontier(prompt, max_tokens=2048):
    """Dispatch to the configured strong-model provider, with throttling + retry for free-tier rate limits."""
    import os, random
    if C.FRONTIER_MIN_INTERVAL_S:
        wait = C.FRONTIER_MIN_INTERVAL_S - (time.time() - _last_call[0])
        if wait > 0: time.sleep(wait)
    last = None
    for attempt in range(10):
        _last_call[0] = time.time()
        try:
            if C.FRONTIER_PROVIDER == "anthropic":
                return call_anthropic(C.FRONTIER_MODEL, prompt, max_tokens)
            from openai import OpenAI
            c = OpenAI(base_url=C.FRONTIER_BASE_URL, api_key=os.environ[C.FRONTIER_KEY_ENV])
            t = time.time()
            # OpenAI's newer models reject max_tokens and require max_completion_tokens
            tk = "max_completion_tokens" if "api.openai.com" in (C.FRONTIER_BASE_URL or "") else "max_tokens"
            r = c.chat.completions.create(model=C.FRONTIER_MODEL, messages=[{"role": "user", "content": prompt}],
                                          extra_body=C.FRONTIER_EXTRA_BODY or None, **{tk: max_tokens})
            u = r.usage
            return _strip_think(r.choices[0].message.content), u.prompt_tokens, u.completion_tokens, time.time() - t, None
        except ImportError as e:
            raise SystemExit(f"STOP: missing Python package ({e}). Run: pip install -r requirements.txt")
        except KeyError as e:
            raise SystemExit(f"STOP: environment variable {e} is not set in this terminal. "
                             f"Set it (see README) or check FRONTIER_KEY_ENV in config.py.")
        except Exception as e:                      # 429 / 503 / transient errors -> wait and retry
            last = e; msg = str(e).lower()
            if any(k in msg for k in ("perday", "per day", "per_day", "daily")):
                raise SystemExit("STOP: DAILY free-tier quota reached. Finished prompts are cached: rerun the SAME command "
                                 "tomorrow (or switch FRONTIER_MODEL / provider, or use FRONTIER_PROVIDER='gold').\n"
                                 f"Provider message: {str(e)[:300]}")
            if "limit: 0" in msg or "limit\": 0" in msg:
                raise SystemExit("STOP: your free quota for this model is ZERO. Pick another free model in config.py "
                                 f"(FRONTIER_MODEL) or another provider.\nProvider message: {str(e)[:300]}")
            if any(k in msg for k in ("401", "403", "404", "api key", "authentication", "permission", "not found",
                                      "invalid", "unsupported", "no such model", "connection error")):
                raise SystemExit(f"STOP: strong-model call failed and retrying won't help.\n"
                                 f"Provider={C.FRONTIER_PROVIDER} model={C.FRONTIER_MODEL} base_url={C.FRONTIER_BASE_URL}\n"
                                 f"Error: {e}")
            m = re.search(r"retry[^0-9]{0,25}([0-9]+(?:\.[0-9]+)?)\s*s", msg)   # honour the provider's suggested wait
            wait = min(120, float(m.group(1)) + 2) if m else min(90, 2 ** attempt * 4)
            print(f"[strong-model retry {attempt+1}/10] {type(e).__name__}: {str(e)[:160]} -> waiting {wait:.0f}s", flush=True)
            time.sleep(wait + random.random())
    raise SystemExit(f"STOP: strong model still failing after 10 retries. Last error: {last!r}\n"
                     "Finished prompts are cached. Rerun later, raise FRONTIER_MIN_INTERVAL_S, or change model/provider.")
