"""Approach C: Gemini vision tags 200 random test images -> evals/preds_gemini.csv.

JSON mode with a schema whose enums are the allowed labels, so Gemini can only
answer with labels we evaluate. Resumable: products already in the output file
are skipped, so a run stopped by free-tier limits can be restarted.
"""
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.tags import IMAGES, ROOT, SEED, TAGS, label_lists, load_split  # noqa: E402

N = 200
MODEL = "gemini-3.1-flash-lite"
PAUSE_S = 4.5          # stay under the free tier's requests per minute
OUT = ROOT / "evals" / "preds_gemini.csv"

PROMPT = """You are a catalogue manager at a fashion e-commerce shop. Tag the product in this photo.
Choose every value from the allowed labels in the schema only.
- articleType: pick "Other" only if none of the listed types fits.
- baseColour: the main colour of the product itself, not the background.
- gender: who the product is for.
- usage: the occasion it is made for.
Return JSON only."""


def schema(labels):
    return {"type": "object", "required": TAGS,
            "properties": {t: {"type": "string", "enum": labels[t]} for t in TAGS}}


def main():
    load_dotenv(ROOT / ".env")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                          http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)))
    df = load_split()
    labels = label_lists(df)
    sample = df[df["split"] == "test"].sample(N, random_state=SEED)
    config = types.GenerateContentConfig(
        response_mime_type="application/json", response_json_schema=schema(labels),
        thinking_config=types.ThinkingConfig(thinking_level="LOW"))

    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["id"])
    rows = done.to_dict("records")
    todo = sample[~sample["id"].isin(done["id"])]
    print(f"{len(done)} done, {len(todo)} to go")

    for n, pid in enumerate(todo["id"], 1):
        image = types.Part.from_bytes(data=(IMAGES / f"{pid}.jpg").read_bytes(), mime_type="image/jpeg")
        for attempt in range(8):
            start = time.perf_counter()
            try:
                r = client.models.generate_content(model=MODEL, contents=[image, PROMPT], config=config)
                pred = json.loads(r.text)
                break
            except (errors.APIError, json.JSONDecodeError) as e:
                wait = 10 * (attempt + 1)
                print(f"  {pid}: {getattr(e, 'code', 'bad JSON')}, retry in {wait} s", flush=True)
                time.sleep(wait)
        else:
            print(f"  {pid}: gave up")
            continue
        rows.append({"id": pid, **{t: pred.get(t) for t in TAGS},
                     "seconds": round(time.perf_counter() - start, 2)})
        pd.DataFrame(rows).to_csv(OUT, index=False)
        if n % 20 == 0:
            print(f"  {len(rows)} / {N}", flush=True)
        time.sleep(PAUSE_S)
    print(f"saved {len(rows)} predictions -> {OUT}")


if __name__ == "__main__":
    main()
