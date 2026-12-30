"""One door for every model call: timing, tokens, cost, retries and a log."""
import json
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# First choice, then the backup. Prices: (input, output) per 1 million tokens.
MODELS = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (1.50, 7.50),
}
LOG_FILE = "calls.jsonl"
TRIES = 3
RETRY_CODES = {429, 500, 503, 504}

client = genai.Client(http_options=types.HttpOptions(timeout=30_000))


def log(row):
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(row) + "\n")


def ask(prompt, models=MODELS):
    for model, (price_in, price_out) in models.items():
        for attempt in range(1, TRIES + 1):
            row = {"time": time.time(), "model": model, "attempt": attempt}
            start = time.perf_counter()
            try:
                response = client.models.generate_content(model=model, contents=prompt)
            except Exception as e:
                code = getattr(e, "code", None)
                row.update(ok=False, error=type(e).__name__, code=code,
                           seconds=round(time.perf_counter() - start, 2), cost=0)
                log(row)
                if code in (400, 401, 403):
                    raise
                if code and code not in RETRY_CODES:
                    break
                if attempt < TRIES:
                    time.sleep(2 ** attempt)
                continue
            usage = response.usage_metadata
            tokens_in = usage.prompt_token_count
            tokens_out = usage.total_token_count - tokens_in
            row.update(ok=True, seconds=round(time.perf_counter() - start, 2),
                       tokens_in=tokens_in, tokens_out=tokens_out,
                       cost=(tokens_in * price_in + tokens_out * price_out) / 1_000_000)
            log(row)
            return response.text, row
    raise RuntimeError("Every model failed. See " + LOG_FILE)
