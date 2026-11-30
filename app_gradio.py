"""Visual Product Tagger, Gradio version for a Hugging Face ZeroGPU Space.

Same behaviour as the Streamlit app (app/app.py). On the Space it runs as app.py
(scripts/build_space.sh). Locally: python app_gradio.py
"""
import html
import os
import sys
import time
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import clip_model  # noqa: E402
from app.report import NAMES, about_markdown, label_text, summary  # noqa: E402
from app.tagger import load_classifiers, tag_image  # noqa: E402
from app.tags import ROOT  # noqa: E402

# On ZeroGPU, @spaces.GPU borrows a GPU per call. Elsewhere (no spaces package,
# or not on ZeroGPU) the decorator does nothing and the model runs on CPU/MPS.
try:
    import spaces
    gpu = spaces.GPU(duration=15)
except ImportError:
    def gpu(fn):
        return fn

ON_ZERO_GPU = os.environ.get("SPACES_ZERO_GPU") is not None or os.environ.get("ACCELERATOR") == "zero"
EXAMPLES = sorted((ROOT / "app" / "examples").glob("*.jpg"))

# ZeroGPU wants models on "cuda" at module level, not moved inside the GPU function
MODEL, PREPROCESS, _, DEVICE = clip_model.load("cuda" if ON_ZERO_GPU else None)
PROBES, THRESHOLDS = load_classifiers()

BADGE = ('<span style="background:{bg};color:#fff;border-radius:999px;padding:2px 10px;'
         'font-size:0.85em;white-space:nowrap">{text}</span>')


@gpu
def predict(image):
    return tag_image(image, MODEL, PREPROCESS, DEVICE, PROBES, THRESHOLDS)


def tags_html(rows):
    out = ['<table style="width:100%;border-collapse:collapse">',
           "<tr><th align='left'>Tag</th><th align='left'>Value</th>"
           "<th align='left'>Confidence (threshold)</th><th align='left'></th></tr>"]
    for r in rows:
        badge = (BADGE.format(bg="#2e7d32", text="✓ Auto-tagged") if r["auto"]
                 else BADGE.format(bg="#e67700", text="Needs review"))
        out.append(
            f"<tr style='border-top:1px solid rgba(128,128,128,0.3)'>"
            f"<td><b>{NAMES[r['tag']]}</b></td><td>{html.escape(label_text(r))}</td>"
            f"<td>{r['confidence']:.0%} ({r['threshold']:.0%})</td><td>{badge}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def run(image):
    if image is None:
        return "", ""
    start = time.perf_counter()
    rows = predict(image)
    seconds = time.perf_counter() - start
    head = (f"### {summary(rows)}\nTagged in {seconds:.2f} s. A tag is auto-tagged when its confidence is at "
            "or above its threshold; below it, a person should check it.")
    return head, tags_html(rows)


with gr.Blocks(title="Visual Product Tagger") as demo:
    gr.Markdown("# Visual Product Tagger\nUpload a fashion product photo and get its catalogue tags. "
                "Confident tags are auto-tagged; the rest are flagged for a person to check.")
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(type="pil", label="Product photo", sources=["upload", "clipboard"])
            gr.Examples(examples=[str(p) for p in EXAMPLES], inputs=image, label="…or try an example")
        with gr.Column(scale=2):
            head = gr.Markdown()
            table = gr.HTML()
    with gr.Accordion("About: how accurate is it?", open=False):
        gr.Markdown(about_markdown())
    image.change(run, inputs=image, outputs=[head, table])


if __name__ == "__main__":
    demo.launch()
