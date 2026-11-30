# Visual Product Tagger

> For catalogue managers at fashion e-commerce companies: upload a product photo, get its category, colour, gender and usage tags with confidence, and see which tags need a human check.

### [▶ Live demo](https://huggingface.co/spaces/kapilbabel/visual-product-tagger)

**PM:** Kapil Babel · **Sprint 4** · **Cost:** €0

![Visual Product Tagger on Hugging Face: a red T-shirt tagged Apparel / Topwear / Tshirts / Red / Men / Casual, 6 of 6 tags auto-tagged](docs/demo.png)

## The problem
Every new product in a fashion shop is tagged by hand from its photo: category, colour, gender, usage. With thousands of new items a season this is slow, and it's inconsistent: one person tags "Navy Blue", the next "Blue". Bad tags break filters and search, so customers don't find the product. The team shouldn't have to look at every item, only at the ones a model is unsure about. ([problem statement](docs/01-problem.md))

## What it does
1. Upload a product photo (or pick one of 6 examples).
2. Get 6 tags: category at three levels (masterCategory, subCategory, articleType), colour, gender and usage, each with a confidence.
3. Each tag is either **✓ Auto-tagged** (confidence at or above its threshold) or **Needs review** (a person should check it). The app says how many of the 6 can go live as they are.

## Approaches compared
Four approaches, on a held-out test set of 8,889 products that no model saw in training. Gemini only ran on 200 of them (free-tier limits), so all four are also compared on those same 200.

| Tag | Baseline (most common label) | A: CLIP zero-shot | **B: CLIP + classifier** | C: Gemini (200 images) |
|---|---|---|---|---|
| subCategory | 34.7% | 67.3% | **96.8%** | 90.5% (B: 95.5%) |
| articleType | 15.9% | 61.9% | **89.7%** | 87.0% (B: 89.0%) |
| Colour (merged groups) | 21.4% | 62.2% | **76.8%** | 66.5% (B: 74.0%) |
| Colour (exact) | 21.4% | 43.7% | **70.9%** | 56.5% (B: 68.0%) |
| Gender | 50.4% | 50.7% | **92.5%** | 94.5% (B: 93.0%) |
| Usage | 78.1% | 34.7% | **91.4%** | 87.5% (B: 92.0%) |
| Seconds per image | 0 | 0.02 s (CPU) | **0.02 s (CPU)** | median 2.2 s, max 148 s |

Accuracy on the full test set; the Gemini column is on its 200-image sample, with B on the same images in brackets. Full tables with macro-F1: [docs/04-evals.md](docs/04-evals.md).

**Winner: B, CLIP embeddings + one logistic regression per tag** ([ADR-001](docs/decisions/ADR-001-clip-plus-classifier.md)):
- **Most accurate.** It beats Gemini on 6 of 7 rows of the shared sample; Gemini is ahead only on gender, by 3 images. B learns *this shop's* own label conventions (what it calls "Topwear" vs. "Dress", "Navy Blue" vs. "Blue"); general models can't know them.
- **Fast and free.** 0.02 s per image on a CPU, no API, no product images sent to a third party. Gemini on the free tier was slow, rate-limited and returned 503 errors.
- **Confidence comes for free**, which the human-review step needs.
- Zero-shot CLIP (A) isn't usable: on usage it is worse than always saying "Casual".

## Results
| Metric | Target | Result |
|---|---|---|
| Category accuracy (subCategory) | ≥ 90% | ✅ 96.8% (masterCategory 99.5%; articleType 89.7%, just under) |
| Colour accuracy (merged groups) | ≥ 80% | ❌ 76.8% (exact colour 70.9%) |
| Speed | < 2 s per image | ✅ 0.02 s on CPU. On the live Space the first call after idle waits several seconds for a GPU |
| Cost | €0 | ✅ Open models, free Hugging Face ZeroGPU Space |
| Human review | A clear % flagged | ✅ 30.1% of products fully automatic; 69.9% need ≥ 1 tag checked, mostly colour |

## Human review: 30% of products need no human, and colour is the bottleneck
Each tag has its own confidence threshold: the lowest one where auto-accepted tags are ≥ 95% right on a validation split carved from the training data (96% for colour and articleType, as a safety margin). The thresholds were then applied unchanged to the test set ([ADR-002](docs/decisions/ADR-002-human-review-threshold.md)).

| Tag | Threshold | Auto-accepted | Accuracy when auto-accepted | Sent to review |
|---|---|---|---|---|
| masterCategory, subCategory | 0.00 | 100% | 99.5%, 96.8% | 0% |
| articleType | 0.71 | 84.4% | 95.7% | 15.6% |
| **Colour (groups)** | 0.89 | 43.0% | 94.9% (±0.7 pp) | **57.0%** |
| Gender | 0.63 | 93.5% | 95.3% | 6.5% |
| Usage | 0.75 | 89.2% | 95.1% | 10.8% |

- **30.1% of products go live with no human at all.** 52.0% need one tag checked, only 2.2% need three or more.
- **Colour drives the review load.** It alone sends 57% of products to review; without colour, 71.7% would be fully automatic. Most colour errors are between dark shades (Navy Blue → Blue, Grey → Black, Brown → Black) on tiny photos with inconsistent catalogue labels.
- **Category needs no review:** it's above 95% at any confidence.
- Colour lands at 94.9% on test, 0.1 pp under 95%. That's inside the ±0.7 pp confidence interval, so we kept the threshold rather than tune it on the test set.
- 95% per tag isn't 95% per product: 83.1% of the fully automatic products have all 6 tags right.

![Coverage vs. accuracy per tag](docs/figures/coverage_vs_accuracy.png)

## How it works
```mermaid
flowchart LR
  P[Product photo] --> C[CLIP ViT-B-32<br/>image embedding]
  C --> L[6 logistic regressions<br/>one per tag]
  L --> T[per-tag threshold]
  T --> A[✓ Auto-tagged]
  T --> R[Needs review]
```

- **CLIP image embeddings.** [open_clip](https://github.com/mlfoundations/open_clip) ViT-B-32 (LAION-2B weights) turns each photo into a 512-number vector. [`app/clip_model.py`](app/clip_model.py)
- **One classifier per tag**, trained on 35,552 catalogue photos in ~10 s on a laptop and shipped with the app (`models/probe.joblib`, 0.4 MB). Rare article types (< 50 images) are grouped as "Other". [`scripts/clip_models.py`](scripts/clip_models.py)
- **Colour as groups.** 46 shades are merged into 14 groups (Navy Blue, Teal → Blue); the confidence is the group's summed probability, and the exact shade is shown alongside. [`app/tags.py`](app/tags.py)
- **Per-tag thresholds** in [`models/thresholds.json`](models/thresholds.json), picked by [`scripts/review_threshold.py`](scripts/review_threshold.py).
- **Two front ends, one core.** The Gradio app ([`app_gradio.py`](app_gradio.py)) runs on the Hugging Face Space; the Streamlit app ([`app/app.py`](app/app.py)) is for local use. Both share prediction ([`app/tagger.py`](app/tagger.py)) and text ([`app/report.py`](app/report.py)).

## Key product decisions
- [ADR-001: CLIP embeddings + a trained classifier, not zero-shot CLIP or Gemini](docs/decisions/ADR-001-clip-plus-classifier.md)
- [ADR-002: Per-tag confidence thresholds for human review, set for 95% accuracy](docs/decisions/ADR-002-human-review-threshold.md)
- [ADR-003: Host on a Gradio Space with ZeroGPU, keep Streamlit for local use](docs/decisions/ADR-003-hosting.md)

## Limitations & what's next
- **Tiny training images.** The photos are 60 × 80 px, which is likely why colour stalls at 77%: dark shades are hard to tell apart at that size. Higher-resolution photos, or reading the colour from the product's own pixels, is the cheapest way to cut review.
- **Out-of-distribution photos.** The model has only seen clean catalogue shots from one Indian fashion shop (2011–2012 mostly). Lifestyle photos, models in a scene, drawings or other product types can be tagged wrongly *with high confidence*, so the review threshold doesn't protect against them. The 6 examples in the demo are simple drawings made for it, not catalogue photos.
- **Labels are the shop's own, with their inconsistencies** ("Navy Blue" vs. "Blue"), so 100% isn't reachable and some "errors" are label noise.
- **Rare classes are weak.** High accuracy hides small classes such as Free Items or Party usage (usage macro-F1 0.48).
- **Season is not predicted:** it reflects when an item was catalogued, not what it looks like.
- **Cold starts.** On ZeroGPU, the first call after idle waits for a GPU (a few seconds), and visitors share a daily GPU quota.
- **Next:** retrain from reviewers' corrections, bulk upload, and a second colour signal.

## Built with
Python · open_clip (CLIP ViT-B-32, LAION-2B) · scikit-learn · PyTorch · Gradio on Hugging Face ZeroGPU · Streamlit · Gemini API (`gemini-3.1-flash-lite`, free tier, comparison only)

**Data:** [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) by Param Aggarwal on Kaggle, MIT licence: 44,441 product photos and catalogue labels from [Myntra](https://www.myntra.com), an Indian fashion shop. The photos are Myntra's, so **the images are not redistributed** in this repo or the Space; only the trained classifiers (which contain no images) are. Details and known gaps: [data card](docs/data-card.md).

## Run locally
Needs Python 3.12. The app needs no keys.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app_gradio.py               # Gradio, http://localhost:7860
streamlit run app/app.py           # or Streamlit, http://localhost:8501
```

- Tests: `pytest -q`
- **Reproduce the evals** (needs a [Kaggle](https://www.kaggle.com/docs/api) token; Gemini also needs `GEMINI_API_KEY` in `.env`, see [`.env.example`](.env.example)):
  ```bash
  kaggle datasets download paramaggarwal/fashion-product-images-small -p data --unzip
  python scripts/make_split.py       # repair styles.csv, 80/20 split
  python scripts/embed.py            # CLIP embeddings, ~5 min on Apple MPS
  python scripts/clip_models.py      # baseline, A, B → models/probe.joblib
  python scripts/gemini_sample.py    # C on 200 test images (optional, slow)
  python scripts/evaluate.py         # results tables and confusion matrices
  python scripts/review_threshold.py # thresholds → models/thresholds.json
  ```
- **Hugging Face Space:** `scripts/build_space.sh` builds `space/`, then `hf upload <user>/visual-product-tagger space . --repo-type space`, and select ZeroGPU under Settings → Space hardware ([ADR-003](docs/decisions/ADR-003-hosting.md)).
