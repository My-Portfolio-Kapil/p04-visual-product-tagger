"""Compare baseline, A (CLIP zero-shot), B (CLIP + classifier) and C (Gemini).

Per tag: accuracy and macro-F1 on the full test set (baseline, A, B) and on the
200-image Gemini sample (all four). Colour also on merged groups. Writes
evals/results.json, confusion matrices to docs/figures/ and prints the tables.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.tags import ROOT, TAGS, colour_group, load_split  # noqa: E402

EVALS = ROOT / "evals"
FIGURES = ROOT / "docs" / "figures"
APPROACHES = {"baseline": "Baseline (majority)", "zeroshot": "A: CLIP zero-shot",
              "probe": "B: CLIP + classifier", "gemini": "C: Gemini"}
ROWS = [*TAGS[:4], "baseColour (groups)", *TAGS[4:]]


def truth_and_pred(truth, preds, row):
    tag = row.replace(" (groups)", "")
    t = truth.set_index("id")[tag]
    p = preds.set_index("id")[tag].reindex(t.index)
    keep = t.notna() & p.notna()
    t, p = t[keep].astype(str), p[keep].astype(str)
    if row != tag:
        t, p = t.map(colour_group), p.map(colour_group)
    return t, p


def scores(truth, preds):
    out = {}
    for row in ROWS:
        t, p = truth_and_pred(truth, preds, row)
        out[row] = {"accuracy": accuracy_score(t, p),
                    "macro_f1": f1_score(t, p, average="macro", labels=sorted(t.unique()), zero_division=0),
                    "n": len(t)}
    return out


def confusion(truth, preds, row, top, title, path):
    t, p = truth_and_pred(truth, preds, row)
    labels = t.value_counts().index[:top].tolist()
    keep = t.isin(labels)
    cm = confusion_matrix(t[keep], p[keep].where(p[keep].isin(labels), "(other)"), labels=labels + ["(other)"])
    cm = cm[:len(labels)] / cm[:len(labels)].sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(0.45 * len(labels) + 3, 0.42 * len(labels) + 2))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels) + 1), labels + ["(other)"], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    pairs = pd.crosstab(t, p)
    off = [(a, b, pairs.loc[a, b]) for a in pairs.index for b in pairs.columns if a != b and pairs.loc[a, b] > 0]
    return sorted(off, key=lambda x: -x[2])[:8]


def main():
    df = load_split()
    test = df[df["split"] == "test"]
    preds = {k: pd.read_csv(EVALS / f"preds_{k}.csv") for k in APPROACHES if (EVALS / f"preds_{k}.csv").exists()}
    sample_ids = preds["gemini"]["id"] if "gemini" in preds else pd.Series(dtype=int)
    sample = test[test["id"].isin(sample_ids)]

    results = {"full": {k: scores(test, p) for k, p in preds.items() if k != "gemini"},
               "sample": {k: scores(sample, p) for k, p in preds.items()},
               "n_test": len(test), "n_sample": len(sample)}

    timings = json.loads((EVALS / "timings.json").read_text())
    results["seconds_per_image"] = {
        "baseline": 0.0,
        "zeroshot": timings.get("single_image_cpu", {}).get("median_s"),
        "probe": timings.get("single_image_cpu", {}).get("median_s"),
        "probe_mps": timings.get("single_image_mps", {}).get("median_s"),
        "gemini": float(preds["gemini"]["seconds"].median()) if "gemini" in preds else None,
    }

    FIGURES.mkdir(parents=True, exist_ok=True)
    results["confusions"] = {
        "colour": confusion(test, preds["probe"], "baseColour", 15,
                            "B: CLIP + classifier, baseColour (15 most common, row %)",
                            FIGURES / "confusion-colour.png"),
        "colour_groups": confusion(test, preds["probe"], "baseColour (groups)", 14,
                                   "B: CLIP + classifier, colour groups (row %)",
                                   FIGURES / "confusion-colour-groups.png"),
        "subCategory": confusion(test, preds["probe"], "subCategory", 20,
                                 "B: CLIP + classifier, subCategory (20 most common, row %)",
                                 FIGURES / "confusion-subcategory.png"),
    }
    (EVALS / "results.json").write_text(json.dumps(results, indent=2, default=str))

    for scope, n in [("full", len(test)), ("sample", len(sample))]:
        names = [k for k in APPROACHES if k in results[scope]]
        print(f"\n### {'Full test set' if scope == 'full' else 'Gemini sample'} ({n:,} images): accuracy (macro-F1)")
        print("| Tag | " + " | ".join(APPROACHES[k] for k in names) + " |")
        print("|---|" + "---|" * len(names))
        for row in ROWS:
            cells = [f"{results[scope][k][row]['accuracy']:.1%} ({results[scope][k][row]['macro_f1']:.2f})" for k in names]
            print(f"| {row} | " + " | ".join(cells) + " |")
    print("\nseconds per image:", results["seconds_per_image"])
    for k, v in results["confusions"].items():
        print(f"\ntop confusions {k}:", [(a, b, int(c)) for a, b, c in v])


if __name__ == "__main__":
    main()
