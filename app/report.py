"""Text shared by the Streamlit and Gradio apps: tag names, labels and the About section."""
import json

from app.tags import ROOT, TAGS

EVALS = ROOT / "evals"
NAMES = {"masterCategory": "Category", "subCategory": "Subcategory", "articleType": "Article type",
         "baseColour": "Colour", "gender": "Gender", "usage": "Usage"}


def label_text(row):
    if row["tag"] == "articleType" and row["label"] == "Other":
        return "Other (rare type)"
    if row["shade"]:
        return f"{row['label']} (shade: {row['shade']})"
    return row["label"]


def summary(rows):
    return f"{sum(r['auto'] for r in rows)} of {len(rows)} tags auto-tagged"


def about_markdown():
    results = json.loads((EVALS / "results.json").read_text())["full"]["probe"]
    review = json.loads((EVALS / "review.json").read_text())
    lines = [
        "CLIP ViT-B-32 image embeddings plus one logistic-regression classifier per tag, trained on 35,552 "
        "catalogue photos from the [Fashion Product Images](https://www.kaggle.com/datasets/paramaggarwal/"
        "fashion-product-images-small) dataset (Myntra). Tested on 8,889 held-out products.",
        "",
        "| Tag | Accuracy (all products) | Threshold | Auto-tagged | Accuracy when auto-tagged | Needs review |",
        "|---|---|---|---|---|---|",
    ]
    for tag in TAGS:
        acc = results["baseColour (groups)" if tag == "baseColour" else tag]["accuracy"]
        r = review[tag]
        lines.append(f"| {NAMES[tag]}{' (groups)' if tag == 'baseColour' else ''} | {acc:.1%} | "
                     f"{r['threshold']:.2f} | {r['auto_accepted']:.1%} | {r['accuracy_auto_accepted']:.1%} | "
                     f"{r['human_review']:.1%} |")
    p = review["products"]
    lines += [
        "",
        f"- **{p['fully_auto']:.0%} of products need no human at all**; the rest need at least one tag checked, "
        "mostly colour.",
        "- Colour is shown as a group (e.g. Navy Blue → Blue), because exact shades are only 71% right.",
        "- **Trained on small 60 × 80 px catalogue photos of an Indian fashion shop.** Photos that look very "
        "different (lifestyle shots, drawings, other product types) can be tagged wrongly with high confidence.",
        "- The example images are simple drawings made for this demo, not catalogue photos.",
    ]
    return "\n".join(lines)
