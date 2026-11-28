"""Compute CLIP image embeddings for every product once -> data/embeddings.npy.

Row i of embeddings.npy belongs to row i of data/split.csv.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import clip_model  # noqa: E402
from app.tags import DATA, IMAGES, load_split  # noqa: E402

BATCH = 256
OUT = DATA / "embeddings.npy"

df = load_split()
model, preprocess, _, dev = clip_model.load()
print(f"{len(df):,} images on {dev}")

start = time.perf_counter()
chunks = []
for i in range(0, len(df), BATCH):
    ids = df["id"].iloc[i:i + BATCH]
    chunks.append(clip_model.embed_images(model, preprocess, [Image.open(IMAGES / f"{x}.jpg") for x in ids], dev))
    if i // BATCH % 20 == 0:
        print(f"  {i + len(ids):,} / {len(df):,}", flush=True)
seconds = time.perf_counter() - start

np.save(OUT, np.concatenate(chunks))
timing = {"device": dev, "images": len(df), "seconds": round(seconds, 1),
          "seconds_per_image_batched": seconds / len(df)}
(DATA / "embed_timing.json").write_text(json.dumps(timing, indent=2))
print(f"saved {OUT} in {seconds:.0f} s ({1000 * seconds / len(df):.1f} ms per image, batched)")
