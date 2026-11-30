"""Sends ONE tiny request to the configured strong model and prints the provider's FULL reply/error.
Run:  python diag_frontier.py      (never prints your key)"""
import os, sys
import config as C
print("provider:", C.FRONTIER_PROVIDER, "| model:", C.FRONTIER_MODEL, "| base_url:", C.FRONTIER_BASE_URL)
print("key env var:", C.FRONTIER_KEY_ENV, "->", "SET" if os.environ.get(C.FRONTIER_KEY_ENV) else "NOT SET")
if C.FRONTIER_PROVIDER != "openai_compat":
    sys.exit("This diagnostic is for FRONTIER_PROVIDER = 'openai_compat'.")
from openai import OpenAI
c = OpenAI(base_url=C.FRONTIER_BASE_URL, api_key=os.environ[C.FRONTIER_KEY_ENV], max_retries=0)
try:
    tk = "max_completion_tokens" if "api.openai.com" in (C.FRONTIER_BASE_URL or "") else "max_tokens"
    r = c.chat.completions.create(model=C.FRONTIER_MODEL, messages=[{"role": "user", "content": "Say hi"}], extra_body=C.FRONTIER_EXTRA_BODY or None, **{tk: 400})
    print("SUCCESS:", r.choices[0].message.content, "| usage:", r.usage)
except Exception as e:
    print("ERROR TYPE:", type(e).__name__)
    resp = getattr(e, "response", None)
    if resp is not None:
        print("HTTP STATUS:", resp.status_code)
        for h in ("retry-after", "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests",
                  "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-requests"):
            if h in resp.headers: print(f"{h}: {resp.headers[h]}")
        print("BODY:", resp.text[:1500])
    else:
        print(e)
