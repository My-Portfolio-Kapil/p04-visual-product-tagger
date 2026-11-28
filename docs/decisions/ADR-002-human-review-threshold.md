# ADR-002: Per-tag confidence thresholds for human review, set for 95% accuracy

- **Date:** 2026-11-28 (revised the same day: 96% validation margin for colour and articleType)
- **Status:** accepted
- **Context:** The tagger is right 77–99% of the time depending on the tag ([evals](../04-evals.md)). A catalogue team can't publish wrong tags, because they break filters and search, but checking every product by hand is the work we want to remove. The classifiers return a confidence per tag, so low-confidence tags can go to a person and the rest can go live.
- **Options considered:**
  - **A. No review: accept everything.** Pros: zero manual work. Cons: colour would be wrong for 23% of products.
  - **B. One threshold for all tags.** Pros: simple to explain. Cons: confidence means different things per tag. A threshold strict enough for colour would send many correct category tags to review for no gain.
  - **C. One threshold per tag, the lowest that reaches a target accuracy on a validation split from train.** Pros: each tag gets exactly as much review as it needs; the target is a business number (95% of published tags right), and the thresholds are set without touching the test set. Cons: six numbers to maintain; they must be re-tuned when the model is retrained.
- **Decision:** C, with **95% accuracy of auto-accepted tags** as the goal and colour judged on merged groups.
  - A 95% validation target left colour (93.8%) and articleType (94.6%) just short on test. So these two use a **96% validation target** as a safety margin.
  - The thresholds are stored in `models/thresholds.json` and read by the app:

  | Tag | Validation target | Threshold |
  |---|---|---|
  | masterCategory, subCategory | 95% | 0.00 (never reviewed) |
  | gender | 95% | 0.63 |
  | articleType | 96% | 0.71 |
  | usage | 95% | 0.75 |
  | colour (groups) | 96% | 0.89 |

- **Consequences:**
  - On the test set:
    - **30.1% of products** go live with no human at all;
    - **52.0% need one tag checked**, and only 2.2% need three or more;
    - colour causes most of the review: it alone sends 57% of products.
  - **Colour is still 0.1 pp short:** 94.9% on test. Choosing a higher threshold from the test set would be tuning on test. If 95% is a hard requirement, the next step is a 97% validation target for colour, which means more review.
  - The margin cost review: fully automatic products went from 35.3% to 30.1%.
  - The cheapest way to cut review further is better colour, e.g. higher-resolution photos or a colour read from the product's pixels. Category is already good enough to automate fully.
  - 95% per tag gives ~83% of fully automatic products with every tag right. If the business needs whole products right, raise the per-tag target.
