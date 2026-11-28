# ADR-002: Per-tag confidence thresholds for human review, set for 95% accuracy

- **Date:** 2026-11-28
- **Status:** accepted
- **Context:** The tagger is right 77–99% of the time depending on the tag ([evals](../04-evals.md)). A catalogue team can't publish wrong tags, because they break filters and search, but checking every product by hand is the work we want to remove. The classifiers return a confidence per tag, so low-confidence tags can go to a person and the rest can go live.
- **Options considered:**
  - **A. No review: accept everything.** Pros: zero manual work. Cons: colour would be wrong for 23% of products.
  - **B. One threshold for all tags.** Pros: simple to explain. Cons: confidence means different things per tag. A threshold strict enough for colour would send many correct category tags to review for no gain.
  - **C. One threshold per tag, the lowest that gives ≥ 95% accuracy on a validation split from train.** Pros: each tag gets exactly as much review as it needs; the target is a business number (95% of published tags right), and the thresholds are set without touching the test set. Cons: six numbers to maintain; they must be re-tuned when the model is retrained.
- **Decision:** C, with a 95% target and colour judged on merged groups. The thresholds are stored in `models/thresholds.json` and read by the app:

  | Tag | Threshold |
  |---|---|
  | masterCategory, subCategory | 0.00 (never reviewed) |
  | gender | 0.63 |
  | articleType | 0.64 |
  | usage | 0.75 |
  | colour (groups) | 0.86 |

- **Consequences:**
  - On the test set:
    - **35.3% of products** go live with no human at all;
    - **50.6% need one tag checked**, and only 1.7% need three or more;
    - colour causes most of the review: it alone sends 51% of products.
  - The cheapest way to cut review further is better colour, e.g. higher-resolution photos or a colour read from the product's pixels. Category is already good enough to automate fully.
  - Colour (93.8%) and articleType (94.6%) end up slightly below 95% on test. If 95% is a hard requirement, re-pick the thresholds for 96% on validation as a margin.
  - 95% per tag gives ~81% of fully automatic products with every tag right. If the business needs whole products right, raise the per-tag target.
