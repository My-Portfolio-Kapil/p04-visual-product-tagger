#!/usr/bin/env bash
# Build the Hugging Face Space folder (Gradio + ZeroGPU) in space/:
# app.py, the app modules, the trained classifiers, the results for the About
# section and the 6 drawn examples. No dataset images, no .env. Upload with:
#   hf upload <user>/visual-product-tagger space . --repo-type space
set -euo pipefail
cd "$(dirname "$0")/.."
GRADIO_VERSION=6.32.0

rm -rf space && mkdir -p space/app space/models space/evals
cp app_gradio.py space/app.py
cp requirements-space.txt space/requirements.txt
cp app/__init__.py app/clip_model.py app/report.py app/tagger.py app/tags.py space/app/
cp -r app/examples space/app/
cp models/probe.joblib models/thresholds.json space/models/
cp evals/results.json evals/review.json space/evals/

cat > space/README.md <<README
---
title: Visual Product Tagger
emoji: 🏷️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: ${GRADIO_VERSION}
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Tag fashion product photos, flag unsure tags for review
---

# Visual Product Tagger

Upload a fashion product photo and get its catalogue tags (category, colour, gender, usage) with confidence. Tags below their confidence threshold are flagged for human review.

Runs on ZeroGPU (select it under Settings → Hardware). Code, evaluation and decisions: https://github.com/My-Portfolio-Kapil/p04-visual-product-tagger
README

find space -type f | sort
du -sh space
