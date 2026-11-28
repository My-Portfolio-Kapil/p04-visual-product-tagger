#!/usr/bin/env bash
# Copy only what the Hugging Face Space needs into space/ (no dataset, no images
# except the 6 drawn examples). Upload with:
#   hf upload <user>/visual-product-tagger space . --repo-type space
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf space && mkdir -p space/app space/models space/evals
cp Dockerfile requirements-app.txt README.md space/
cp app/__init__.py app/app.py app/clip_model.py app/tagger.py app/tags.py space/app/
cp -r app/examples space/app/
cp models/probe.joblib models/thresholds.json space/models/
cp evals/results.json evals/review.json space/evals/
find space -type f | sort
du -sh space
