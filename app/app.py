"""Visual Product Tagger: product photo -> tags with confidence and a review flag.

Run: streamlit run app/app.py
"""
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import clip_model  # noqa: E402
from app.report import NAMES, about_markdown, label_text, summary  # noqa: E402
from app.tagger import load_classifiers, tag_image  # noqa: E402
from app.tags import ROOT  # noqa: E402

EXAMPLES = ROOT / "app" / "examples"


@st.cache_resource(show_spinner="Loading the CLIP model (first start only)…")
def load_models():
    model, preprocess, _, dev = clip_model.load()
    probes, thresholds = load_classifiers()
    return model, preprocess, dev, probes, thresholds


def show_tags(rows, seconds):
    st.subheader(summary(rows))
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
        st.markdown(about_markdown())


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
