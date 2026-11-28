"""Baseline, approach A (CLIP zero-shot) and approach B (CLIP + logistic regression).

Uses the cached image embeddings (scripts/embed.py). Writes test-set predictions
to evals/preds_{baseline,zeroshot,probe}.csv, the trained classifiers to
models/probe.joblib and per-image latency to evals/timings.json.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import clip_model  # noqa: E402
from app.tags import DATA, IMAGES, OTHER, ROOT, TAGS, label_lists, load_split  # noqa: E402

EVALS = ROOT / "evals"
MODELS = ROOT / "models"

# Zero-shot prompt per label. Most are "a photo of a {label}"; a few labels need
# plain words to mean anything to CLIP.
PHRASES = {
    "masterCategory": {"Apparel": "clothing", "Accessories": "a fashion accessory", "Footwear": "footwear",
                       "Personal Care": "a personal care product", "Free Items": "a free gift item",
                       "Sporting Goods": "sporting goods", "Home": "a home furnishing product"},
    "gender": {"Men": "a product for men", "Women": "a product for women", "Unisex": "a unisex product",
               "Boys": "a product for boys", "Girls": "a product for girls"},
    "usage": {"Casual": "casual wear", "Sports": "sportswear", "Ethnic": "ethnic Indian wear",
              "Formal": "formal wear", "Smart Casual": "smart casual wear", "Party": "party wear",
              "Travel": "a travel product", "Home": "a home product"},
}


def prompt(tag, label):
    if tag in PHRASES:
        return f"a photo of {PHRASES[tag][label]}"
    if tag == "baseColour":
        return f"a photo of a {label.lower()} product"
    return f"a photo of a {label.lower()}"


def main():
    df = load_split()
    emb = np.load(DATA / "embeddings.npy")
    train, test = df["split"] == "train", df["split"] == "test"
    labels = label_lists(df)
    out = {name: pd.DataFrame({"id": df.loc[test, "id"].values}) for name in ["baseline", "zeroshot", "probe"]}

    model, preprocess, tokenizer, dev = clip_model.load()
    text_emb, probes = {}, {}
    for tag in TAGS:
        # Baseline: always the most common training label
        out["baseline"][tag] = df.loc[train, tag].mode()[0]

        # A: nearest label prompt. "Other" has no prompt, so zero-shot never predicts it.
        cands = [l for l in labels[tag] if l != OTHER]
        text_emb[tag] = (cands, clip_model.embed_texts(model, tokenizer, [prompt(tag, l) for l in cands], dev))
        sims = emb[test.values] @ text_emb[tag][1].T
        out["zeroshot"][tag] = np.array(cands)[sims.argmax(1)]

        # B: logistic regression on the embeddings, rows with a label only
        fit = train & df[tag].notna()
        start = time.perf_counter()
        clf = LogisticRegression(C=10, max_iter=3000).fit(emb[fit.values], df.loc[fit, tag])
        proba = clf.predict_proba(emb[test.values])
        out["probe"][tag] = clf.classes_[proba.argmax(1)]
        out["probe"][f"{tag}_conf"] = proba.max(1).round(4)
        probes[tag] = clf
        print(f"{tag}: trained in {time.perf_counter() - start:.0f} s, {len(clf.classes_)} classes")

    EVALS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    for name, preds in out.items():
        preds.to_csv(EVALS / f"preds_{name}.csv", index=False)
    joblib.dump(probes, MODELS / "probe.joblib")

    # Latency as in the app: one uploaded image -> all 6 tags. MPS here, CPU as on a free host.
    sample = df.loc[test, "id"].head(30).tolist()
    timings = {"embed_all_images": json.loads((DATA / "embed_timing.json").read_text())}
    for d in dict.fromkeys([dev, "cpu"]):
        m, pre, _, _ = clip_model.load(d)
        clip_model.embed_images(m, pre, [Image.open(IMAGES / f"{sample[0]}.jpg")], d)  # warm-up
        per = []
        for pid in sample:
            start = time.perf_counter()
            e = clip_model.embed_images(m, pre, [Image.open(IMAGES / f"{pid}.jpg")], d)
            for tag in TAGS:
                probes[tag].predict_proba(e)
                (e @ text_emb[tag][1].T).argmax()
            per.append(time.perf_counter() - start)
        timings[f"single_image_{d}"] = {"median_s": float(np.median(per)), "max_s": float(np.max(per))}
        print(f"one image on {d}: median {np.median(per):.3f} s, max {np.max(per):.3f} s")
    timings["threads"] = torch.get_num_threads()
    (EVALS / "timings.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
