# ADR-001: CLIP embeddings + a trained classifier, not zero-shot CLIP or Gemini

- **Date:** 2026-11-28
- **Status:** accepted
- **Context:** The tagger must return category, colour, gender and usage for one product photo. The targets are category ≥ 90%, colour ≥ 80% on merged groups, < 2 s per image and €0. We have 35,552 labelled training images from the shop's own catalogue. We compared three approaches on the same test set ([evals](../04-evals.md)).
- **Options considered:**
  - **A. CLIP zero-shot** (image vs. "a photo of a {label}"). Pros: no training, any label list works. Cons: far too inaccurate: subCategory 67.3%, usage 34.7% (worse than always saying "Casual"). It doesn't know the shop's label conventions.
  - **B. CLIP embeddings + one logistic regression per tag.** Pros:
    - best accuracy: subCategory 96.8%, gender 92.5%, usage 91.4%;
    - learns the shop's own tags;
    - 0.02 s per image on CPU, €0;
    - confidence scores come for free (needed for human review);
    - retrains in seconds.

    Cons: needs labelled data; colour reaches only 76.8% on groups; a new tag needs new labels and retraining.
  - **C. Gemini vision** (`gemini-3.1-flash-lite`, JSON with allowed labels). Pros: no training, and it can explain or handle new tags with just a prompt. Cons:
    - lower accuracy than B on 6 of 7 rows (colour groups 66.5% vs. 74.0% on the same 200 images);
    - median 2.2 s but up to 148 s, with 503 errors on the free tier;
    - rate limits make a 1,000-product catalogue take hours;
    - sends product images to an external API;
    - no calibrated confidence.
- **Decision:** B. The CLIP model runs locally, and the classifiers (`models/probe.joblib`, 0.4 MB) ship with the app.
- **Consequences:**
  - Easier: free, fast hosting on a CPU-only Hugging Face Space; one confidence per tag for the human-review threshold (P4-07); retraining when the shop's labels change takes seconds.
  - Harder: colour stays below target, so it will need the most human review; adding a tag needs labelled examples first.
  - Revisit Gemini as a second opinion only if a paid tier is acceptable. It is not better on colour, which is where help is most needed.
