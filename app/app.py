"""Visual Product Tagger: product photo -> tags with confidence and a review flag.

Run: streamlit run app/app.py
"""
import json
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import clip_model  # noqa: E402
from app.tagger import load_classifiers, tag_image  # noqa: E402
from app.tags import ROOT, TAGS  # noqa: E402

EXAMPLES = ROOT / "app" / "examples"
EVALS = ROOT / "evals"
NAMES = {"masterCategory": "Category", "subCategory": "Subcategory", "articleType": "Article type",
         "baseColour": "Colour", "gender": "Gender", "usage": "Usage"}


@st.cache_resource(show_spinner="Loading the CLIP model (first start only)…")
def load_models():
    model, preprocess, _, dev = clip_model.load()
    probes, thresholds = load_classifiers()
    return model, preprocess, dev, probes, thresholds


def label_text(row):
    if row["tag"] == "articleType" and row["label"] == "Other":
        return "Other (rare type)"
    if row["shade"]:
        return f"{row['label']} (shade: {row['shade']})"
    return row["label"]


def show_tags(rows, seconds):
    auto = sum(r["auto"] for r in rows)
    st.subheader(f"{auto} of {len(rows)} tags auto-tagged")
    st.caption(f"Tagged in {seconds:.2f} s. A tag is auto-tagged when its confidence is at or above its "
               "threshold; below it, a person should check it.")
    for r in rows:
        name, value, conf, badge = st.columns([2, 3, 3, 2], vertical_alignment="center")
        name.markdown(f"**{NAMES[r['tag']]}**")
        value.write(label_text(r))
        conf.progress(r["confidence"], text=f"{r['confidence']:.0%} (threshold {r['threshold']:.0%})")
        with badge:
            if r["auto"]:
                st.badge("Auto-tagged", color="green", icon=":material/check:")
            else:
                st.badge("Needs review", color="orange", icon=":material/visibility:")


def about():
    with st.expander("About: how accurate is it?"):
        results = json.loads((EVALS / "results.json").read_text())["full"]["probe"]
        review = json.loads((EVALS / "review.json").read_text())
        st.markdown(
            "CLIP ViT-B-32 image embeddings plus one logistic-regression classifier per tag, trained on "
            "35,552 catalogue photos from the [Fashion Product Images](https://www.kaggle.com/datasets/"
            "paramaggarwal/fashion-product-images-small) dataset (Myntra). Tested on 8,889 held-out products.")
        rows = ["| Tag | Accuracy (all products) | Threshold | Auto-tagged | Accuracy when auto-tagged | Needs review |",
                "|---|---|---|---|---|---|"]
        for tag in TAGS:
            acc = results["baseColour (groups)" if tag == "baseColour" else tag]["accuracy"]
            r = review[tag]
            rows.append(f"| {NAMES[tag]}{' (groups)' if tag == 'baseColour' else ''} | {acc:.1%} | "
                        f"{r['threshold']:.2f} | {r['auto_accepted']:.1%} | {r['accuracy_auto_accepted']:.1%} | "
                        f"{r['human_review']:.1%} |")
        st.markdown("\n".join(rows))
        p = review["products"]
        st.markdown(
            f"- **{p['fully_auto']:.0%} of products need no human at all**; the rest need at least one tag "
            "checked, mostly colour.\n"
            "- Colour is shown as a group (e.g. Navy Blue → Blue), because exact shades are only 71% right.\n"
            "- Trained on small 60 × 80 px catalogue photos of an Indian fashion shop. Photos that look very "
            "different (lifestyle shots, drawings, other product types) can be tagged wrongly with high "
            "confidence.\n"
            "- The example images are simple drawings made for this demo, not catalogue photos.")


def main():
    st.set_page_config(page_title="Visual Product Tagger", page_icon=":material/sell:", layout="wide")
    st.title("Visual Product Tagger")
    st.write("Upload a fashion product photo and get its catalogue tags. Confident tags are auto-tagged; "
             "the rest are flagged for a person to check.")

    upload = st.file_uploader("Product photo", type=["jpg", "jpeg", "png", "webp"])
    examples = sorted(EXAMPLES.glob("*.jpg"))
    choice = st.pills("…or try an example", [p.stem.replace("-", " ") for p in examples],
                      disabled=upload is not None)

    image = None
    if upload is not None:
        image = Image.open(upload)
    elif choice:
        image = Image.open(EXAMPLES / f"{choice.replace(' ', '-')}.jpg")

    if image is not None:
        model, preprocess, dev, probes, thresholds = load_models()
        start = time.perf_counter()
        rows = tag_image(image, model, preprocess, dev, probes, thresholds)
        seconds = time.perf_counter() - start
        left, right = st.columns([1, 2])
        left.image(image, width="stretch")
        with right:
            show_tags(rows, seconds)
    about()


main()
