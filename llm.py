"""One door for every model call: timing, tokens, cost and a log."""
import json
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

MODEL = "gemini-3.5-flash-lite"
PRICE_IN = 0.30    # dollars per 1 million tokens
PRICE_OUT = 2.50
LOG_FILE = "calls.jsonl"

client = genai.Client()


def ask(prompt):
    start = time.perf_counter()
    response = client.models.generate_content(model=MODEL, contents=prompt)
    seconds = time.perf_counter() - start

    usage = response.usage_metadata
    tokens_in = usage.prompt_token_count
    tokens_out = usage.total_token_count - tokens_in
    cost = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1_000_000

    row = {
        "time": time.time(),
        "model": MODEL,
        "seconds": round(seconds, 2),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost": cost,
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(row) + "\n")

    return response.text, row
