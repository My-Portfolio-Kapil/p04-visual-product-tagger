# Evals

## Eval set
- **Data:** Fashion Product Images (Small), 44,441 products with an image and catalogue labels ([data card](data-card.md)).
- **Split:** stratified 80/20 on articleType, seed 42 (`scripts/make_split.py` → `data/split.csv`): **35,552 train, 8,889 test**. All results below are on the test set, which no model saw in training.
- **Gemini sample:** 200 random test images (seed 42), because of free-tier limits. The other approaches are scored on the same 200 for a fair comparison.
- **Tags:** masterCategory (7), subCategory (44), articleType (71: types with ≥ 50 images, the rest → "Other"), baseColour (46, plus 14 merged groups), gender (5), usage (8). Season is dropped: it can't be seen in the photo.
- **Labels are the shop's own catalogue tags**, entered by hand. They include inconsistencies (Navy Blue vs. Blue), so 100% isn't reachable.

## Approaches
| | What | Training |
|---|---|---|
| Baseline | Always the most common label per tag | none |
| A | CLIP zero-shot: open_clip ViT-B-32 (LAION-2B), image vs. "a photo of a {label}" | none |
| B | CLIP + classifier: the same CLIP image embeddings, one logistic regression per tag (C = 10) | 35,552 images, ~10 s on a laptop |
| C | Gemini vision: `gemini-3.1-flash-lite`, JSON mode, schema with the allowed labels as enums | none |

## Metrics and pass bar
| Metric | Definition | Pass bar |
|---|---|---|
| Category accuracy | subCategory accuracy on the test set | ≥ 90% |
| Colour accuracy | baseColour accuracy on merged colour groups (exact also reported) | ≥ 80% |
| Macro-F1 | Mean F1 over classes, so small classes count as much as big ones | reported, no bar |
| Speed | Seconds per image, one uploaded image → all tags | < 2 s |
| Cost | € per 1,000 products | €0 |
| Human review | % of items flagged at the chosen confidence threshold | P4-07 |

## Results (2026-11-28)

### Full test set (8,889 images): accuracy (macro-F1)
| Tag | Baseline | A: CLIP zero-shot | B: CLIP + classifier |
|---|---|---|---|
| masterCategory | 48.2% (0.11) | 69.0% (0.53) | **99.5%** (0.78) |
| subCategory | 34.7% (0.01) | 67.3% (0.43) | **96.8%** (0.80) |
| articleType | 15.9% (0.00) | 61.9% (0.54) | **89.7%** (0.82) |
| baseColour (exact) | 21.4% (0.01) | 43.7% (0.19) | **70.9%** (0.35) |
| baseColour (groups) | 21.4% (0.03) | 62.2% (0.57) | **76.8%** (0.70) |
| gender | 50.4% (0.13) | 50.7% (0.32) | **92.5%** (0.80) |
| usage | 78.1% (0.13) | 34.7% (0.29) | **91.4%** (0.48) |

### Gemini sample (200 test images): accuracy (macro-F1)
| Tag | Baseline | A: CLIP zero-shot | B: CLIP + classifier | C: Gemini |
|---|---|---|---|---|
| masterCategory | 57.0% (0.15) | 74.0% (0.62) | **98.5%** (0.79) | 97.0% (0.78) |
| subCategory | 42.0% (0.02) | 66.0% (0.56) | **95.5%** (0.84) | 90.5% (0.80) |
| articleType | 18.5% (0.01) | 62.5% (0.53) | **89.0%** (0.79) | 87.0% (0.74) |
| baseColour (exact) | 20.0% (0.01) | 38.5% (0.25) | **68.0%** (0.50) | 56.5% (0.37) |
| baseColour (groups) | 20.0% (0.02) | 59.0% (0.53) | **74.0%** (0.66) | 66.5% (0.59) |
| gender | 45.0% (0.12) | 60.5% (0.44) | 93.0% (0.82) | **94.5%** (0.86) |
| usage | 75.5% (0.17) | 36.5% (0.40) | **92.0%** (0.69) | 87.5% (0.64) |

### Speed and cost
| | Seconds per image | Cost per 1,000 products |
|---|---|---|
| Baseline | 0 | €0 |
| A: CLIP zero-shot | 0.02 s on CPU (0.01 s on Apple MPS) | €0: runs on a free CPU host |
| B: CLIP + classifier | 0.02 s on CPU (0.01 s on Apple MPS); max 0.06 s | €0: runs on a free CPU host |
| C: Gemini | median 2.2 s, mean 8.1 s, max 148 s | €0 on the free tier, but rate-limited: we paced calls 4.5 s apart and still got 503 "overloaded" errors, so 200 images took over an hour. ~1,000 images at this pace ≈ 2 h. Paid-tier price not measured |

Speed is one uploaded image → all 6 tags, median of 30 images, after the model is loaded. Embedding all 44,441 images in batches took 301 s on Apple MPS (6.8 ms per image).

### Against the targets (approach B)
| Target | Result |
|---|---|
| Category ≥ 90% (subCategory) | ✅ subCategory 96.8%. masterCategory 99.5%; articleType 89.7%, just under 90% |
| Colour ≥ 80% on groups | ❌ **76.8%** (exact colour 70.9%) |
| < 2 s per image | ✅ 0.02 s on CPU |
| €0 | ✅ |
| Human review % | Pending (P4-07) |

## Findings
1. **Training a small classifier on CLIP features (B) wins almost everywhere.** It beats Gemini on 6 of 7 rows of the 200-image sample. Gemini is only slightly better on gender (94.5% vs. 93.0%, i.e. 3 images). B learns *this shop's* conventions: what it calls "Topwear" vs. "Dress", or "Navy Blue" vs. "Blue". General models can't know those.
2. **Zero-shot CLIP (A) isn't good enough.** It's far below B on every tag. On usage it is worse than always saying "Casual" (34.7% vs. 78.1%), and on gender it barely beats the baseline. Words like "casual wear" or "a product for women" don't map well onto these labels.
3. **Colour misses the target.** On a validation split from the training data, training directly on the colour groups or changing the regularisation (C = 1, 10, 100) gave the same ~77%. Most errors are between dark shades: Navy Blue → Blue (96), Grey → Black (79), Navy Blue → Black (59), Brown → Black (58). Likely causes:
   - the 60 × 80 px images;
   - inconsistent catalogue labels;
   - photos where several colours compete.

   The "Multi" group is only 32% correct. Colour is the tag that most needs human review (P4-07). See [confusion-colour-groups.png](figures/confusion-colour-groups.png) and [confusion-colour.png](figures/confusion-colour.png).
4. **Category mistakes are mostly understandable.** Dress → Topwear (31), Innerwear → Topwear (18), Sandal → Shoes (18). See [confusion-subcategory.png](figures/confusion-subcategory.png).
5. **High accuracy, lower macro-F1.** masterCategory is 99.5% accurate but macro-F1 is 0.78, because tiny classes such as Free Items (105 products), Sporting Goods (25) and Home (1) are mostly wrong. The same holds for usage (91.4%, macro-F1 0.48): Smart Casual, Party and Travel are rare. Accuracy alone hides this.
6. **Gemini is slow and unpredictable on the free tier.** Median 2.2 s is close to the 2 s bar, but the mean is 8.1 s and the worst call took 148 s. It also returned 503 "overloaded" errors, as in P3.

## Results log
| Date | Model / version | Score | Notes |
|---|---|---|---|
| 2026-11-28 | Baseline, A, B (C = 10) on 8,889 test images; C on 200 | See tables above | B chosen ([ADR-001](decisions/ADR-001-clip-plus-classifier.md)). Colour 76.8% on groups misses the 80% target |
