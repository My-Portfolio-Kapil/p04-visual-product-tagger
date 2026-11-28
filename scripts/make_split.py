"""Repair styles.csv, then a stratified 80/20 train/test split -> data/split.csv.

Stratified on articleType (after rare types -> 'Other'), the most detailed tag,
so every article type is in both sets in the same proportion.
"""
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.tags import SEED, SPLIT_CSV, load_styles, prepare  # noqa: E402

df = prepare(load_styles())
train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["articleType"])
df["split"] = "train"
df.loc[test.index, "split"] = "test"
df.to_csv(SPLIT_CSV, index=False)

print(f"{len(df):,} products: {len(train):,} train, {len(test):,} test -> {SPLIT_CSV}")
print(f"articleType classes: {df['articleType'].nunique()} (incl. Other: {(df['articleType'] == 'Other').sum():,} products)")
