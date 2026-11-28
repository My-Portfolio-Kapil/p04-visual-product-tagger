# Data card: Fashion Product Images (Small)

## Source
- **Dataset:** [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) by Param Aggarwal on Kaggle (`paramaggarwal/fashion-product-images-small`).
- **Origin:** product photos and catalogue labels from Myntra, an Indian fashion e-commerce site. The labels were entered by hand when the products were catalogued, which is exactly the job this project wants to speed up.
- **Downloaded:** 2026-11-28 with the Kaggle CLI into `data/`. Not committed (`data/` is in `.gitignore`), so re-download it with:
  ```bash
  kaggle datasets download paramaggarwal/fashion-product-images-small -p data --unzip
  ```
  The zip contains everything twice: `data/` and `data/myntradataset/`. The copies are identical (same `styles.csv`, same file names, a sample of 493 images byte-identical), so the second copy was deleted.

## Licence
**MIT**, as stated on the Kaggle dataset page. The photos are Myntra product images, and the uploader's MIT licence may not cover Myntra's own rights to them. So we use them for this non-commercial portfolio project, credit the source and don't redistribute the images.

## Size
- **44,441 images** (`data/images/<id>.jpg`, 628 MB) and **44,446 rows** in `data/styles.csv`.
- **44,441 products have both an image and labels.** 5 rows have no image (ids 12347, 39401, 39403, 39410, 39425).
- The images are **tiny: 60 × 80 px** (99%). 431 are greyscale; almost all of those are labelled black, white, silver, steel or grey, and only 5 have another colour.
- Years 2007–2019, mostly 2011–2012 (67%).

## Columns
| Column | What it is | Classes | Missing |
|---|---|---|---|
| `id` | Product id, also the image file name | – | 0 |
| `masterCategory` | Top level: Apparel, Accessories, Footwear … | 7 | 0 |
| `subCategory` | e.g. Topwear, Shoes, Bags | 45 | 0 |
| `articleType` | e.g. Tshirts, Casual Shoes, Handbags | 143 | 0 |
| `baseColour` | Main colour | 46 | 15 |
| `gender` | Men, Women, Unisex, Boys, Girls | 5 | 0 |
| `season` | Summer, Fall, Winter, Spring | 4 | 21 |
| `usage` | Casual, Sports, Ethnic, Formal … | 8 | 317 |
| `year` | Catalogue year | – | 1 |
| `productDisplayName` | Product title, e.g. "Turtle Check Men Navy Blue Shirt" | – | 7 |

## Class balance
The dataset is heavily imbalanced on every tag.

| Tag | Biggest classes | Long tail |
|---|---|---|
| masterCategory | Apparel 48%, Accessories 25%, Footwear 21%, Personal Care 5% | Free Items 105, Sporting Goods 25, Home 1 |
| subCategory | Topwear 35%, Shoes 17%, Bags 7% | Top 10 = 83%; 15 classes have < 50 images |
| articleType | Tshirts 16%, Shirts 7%, Casual Shoes 6%, Watches 6% | Top 10 = 57%; 73 of 143 classes have < 50 images, 36 have < 10 |
| baseColour | Black 22%, White 12%, Blue 11%, Brown 8%, Grey 6% | Top 10 = 82%; 11 classes have < 50 images |
| gender | Men 50%, Women 42%, Unisex 5% | Boys 830, Girls 655 |
| season | Summer 48%, Fall 26%, Winter 19%, Spring 7% | – |
| usage | Casual 77%, Sports 9%, Ethnic 7%, Formal 5% | Smart Casual 67, Party 29, Travel 26, Home 1 |

## Known gaps
- **Low resolution.** At 60 × 80 px, fine details (texture, small logos, shades like Navy Blue vs. Blue) are hard to see, even for a person. Accuracy here is a lower bound for full-size shop photos.
- **Many near-duplicate colour names.** Navy Blue / Blue / Turquoise Blue / Teal, Grey / Grey Melange / Charcoal / Steel, Beige / Cream / Off White / Nude / Skin. These are hard to tell apart and were probably tagged inconsistently. Plan: report exact accuracy and accuracy on merged colour groups.
- **Season is a catalogue label, not something visible.** Personal Care is 98% "Spring" and Accessories 47% "Winter", so season mostly reflects when the item was catalogued. Expect low accuracy, and judge whether the tag is worth predicting at all.
- **Usage is 77% Casual.** A model that always says "Casual" scores 77%, so we compare against that baseline, not 0.
- **Non-visual and mixed categories.** "Free Items" (mostly "Free Gifts") isn't a product type. Some article types sit under two master categories (e.g. 1 T-shirt under Accessories).
- **Long tail.** Half the article types have under 50 images, too few to train or test reliably. Plan: predict masterCategory and subCategory, and for articleType keep only classes with ≥ 50 images.
- **22 rows don't parse with a plain CSV reader**, because the product name contains commas. Read the first 9 columns normally and join the rest back into the name.
- **One shop, one market, 2011–2012.** Indian fashion catalogue (lots of Kurtas, Sarees and other ethnic wear), mostly from 10+ years ago. Not tested on a European shop.
