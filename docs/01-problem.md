# Problem statement: Visual Product Tagger

**PM:** Kapil · **Sprint:** 4

## User
A catalogue or content manager at a fashion e-commerce company.

## Pain
- Every new product has to be tagged by hand from its photo: category, colour, gender, season and usage (e.g. casual, sports, formal).
- It is slow: thousands of new items per season, each tagged one by one.
- It is inconsistent: different people tag the same item differently ("navy" vs. "blue", "top" vs. "t-shirt"). Bad tags break filters and search, so customers don't find products.

## Why AI
Rules can't read a photo. A vision model can: CLIP can match an image to category and colour names with no training, and a small classifier trained on CLIP features can learn the shop's own tag set. The model also returns a confidence, so the team only checks the items it is unsure about instead of every item.

## What v1 does
1. Upload a product photo.
2. The model predicts the tags, each with a confidence: category at three levels (masterCategory, subCategory, articleType; article types with fewer than 50 images are grouped as "Other"), colour, gender and usage.
3. Items with a low-confidence tag are flagged for human review; the rest can go live as tagged.

## Success metrics
| Metric | Target | How measured |
|---|---|---|
| Category accuracy | ≥ 90% (subCategory) | Held-out test set (P4-06) |
| Colour accuracy | ≥ 80% on merged colour groups (e.g. Navy Blue, Teal → Blue); exact colour reported too | Held-out test set (P4-06) |
| Speed | < 2 s per image | Timed in the app |
| Cost | €0 | Open models and free tiers only (Hugging Face Spaces, Gemini free tier) |
| Human review | A clear % of items flagged for review, at the chosen threshold | Threshold analysis (P4-07) |

## Out of scope (v1)
- Writing product descriptions or titles
- Bulk upload or a connection to a shop backend / PIM
- Season: it reflects when an item was catalogued, not what it looks like (e.g. 98% of personal care items are "Spring"), so it can't be predicted from the photo. See [data card](data-card.md)
- Other tags (material, pattern, fit)
- Retraining from reviewers' corrections
