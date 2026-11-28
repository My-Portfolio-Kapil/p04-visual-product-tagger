"""Tags we predict, how labels are cleaned, and the train/test split.

Season is not predicted: it reflects when an item was catalogued, not what it
looks like (see docs/data-card.md).
"""
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGES = DATA / "images"
STYLES_CSV = DATA / "styles.csv"
SPLIT_CSV = DATA / "split.csv"

TAGS = ["masterCategory", "subCategory", "articleType", "baseColour", "gender", "usage"]
MIN_ARTICLE_IMAGES = 50
OTHER = "Other"
SEED = 42

# Near-duplicate colour names merged into groups a shopper would filter by
COLOUR_GROUPS = {
    "Black": ["Black"],
    "White": ["White", "Off White", "Cream"],
    "Grey": ["Grey", "Grey Melange", "Charcoal"],
    "Metallic": ["Silver", "Gold", "Bronze", "Copper", "Steel", "Metallic"],
    "Blue": ["Blue", "Navy Blue", "Turquoise Blue", "Teal"],
    "Green": ["Green", "Olive", "Sea Green", "Lime Green", "Fluorescent Green"],
    "Red": ["Red", "Maroon", "Burgundy", "Rust"],
    "Pink": ["Pink", "Rose", "Magenta", "Peach"],
    "Purple": ["Purple", "Lavender", "Mauve"],
    "Yellow": ["Yellow", "Mustard"],
    "Orange": ["Orange"],
    "Brown": ["Brown", "Coffee Brown", "Mushroom Brown", "Tan", "Taupe"],
    "Beige": ["Beige", "Nude", "Skin", "Khaki"],
    "Multi": ["Multi"],
}
COLOUR_TO_GROUP = {c: g for g, cs in COLOUR_GROUPS.items() for c in cs}


def colour_group(colour):
    return COLOUR_TO_GROUP.get(colour, colour)


def load_styles(path=STYLES_CSV):
    """styles.csv with the 22 rows whose product name contains commas repaired."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    n = len(header) - 1
    df = pd.DataFrame([r[:n] + [",".join(r[n:])] for r in body], columns=header)
    df["id"] = df["id"].astype(int)
    return df.replace("", pd.NA)


def prepare(df):
    """Keep products with an image; group rare article types into 'Other'."""
    df = df[[(IMAGES / f"{i}.jpg").exists() for i in df["id"]]].copy()
    counts = df["articleType"].value_counts()
    rare = counts[counts < MIN_ARTICLE_IMAGES].index
    df.loc[df["articleType"].isin(rare), "articleType"] = OTHER
    return df[["id", *TAGS, "season", "productDisplayName"]]


def load_split():
    return pd.read_csv(SPLIT_CSV)


def label_lists(df):
    """Allowed labels per tag, sorted, without missing values."""
    return {t: sorted(df[t].dropna().unique()) for t in TAGS}
