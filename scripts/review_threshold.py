"""P4-07: per-tag confidence threshold for auto-accepting a prediction.

1. Split train 80/20 again (validation). Train the same classifiers on the 80%,
   and for each tag find the lowest threshold where predictions at or above it
   are >= 95% accurate on the 20%. Colour is judged on merged groups, using the
   summed probability of each group as its confidence.
2. Apply the thresholds to the test set, using the production classifiers
   (models/probe.joblib, trained on all of train).

Writes models/thresholds.json (used by the app), evals/review.json and
docs/figures/coverage_vs_accuracy.png.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.tags import COLOUR_GROUPS, DATA, ROOT, SEED, TAGS, colour_group, load_split  # noqa: E402

TARGET = 0.95
GRID = np.round(np.arange(0, 1, 0.01), 2)
COLOUR = "baseColour"


def predict(clf, X, tag):
    """(prediction, confidence) per row. Colour: best group and its summed probability."""
    proba = clf.predict_proba(X)
    if tag != COLOUR:
        return clf.classes_[proba.argmax(1)], proba.max(1)
    groups = list(COLOUR_GROUPS)
    member = np.array([[colour_group(c) == g for g in groups] for c in clf.classes_], dtype=float)
    gp = proba @ member
    return np.array(groups)[gp.argmax(1)], gp.max(1)


def truth(df, tag):
    t = df[tag]
    return t.map(colour_group) if tag == COLOUR else t


def lowest_threshold(pred, conf, true):
    for t in GRID:
        keep = conf >= t
        if keep.any() and (pred[keep] == true[keep]).mean() >= TARGET:
            return float(t)
    return None


def curve(pred, conf, true):
    """Coverage and accuracy for every threshold on the grid."""
    rows = []
    for t in GRID:
        keep = conf >= t
        if keep.any():
            rows.append((t, keep.mean(), (pred[keep] == true[keep]).mean()))
    return pd.DataFrame(rows, columns=["threshold", "coverage", "accuracy"])


def main():
    df = load_split()
    emb = np.load(DATA / "embeddings.npy")
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    fit_idx, val_idx = train_test_split(train.index, test_size=0.2, random_state=SEED,
                                        stratify=train["articleType"])
    probes = joblib.load(ROOT / "models" / "probe.joblib")

    thresholds, report, curves = {}, {}, {}
    accepted_all = pd.Series(True, index=test.index)
    for tag in TAGS:
        # 1. Threshold on validation
        f = [i for i in fit_idx if pd.notna(df.at[i, tag])]
        v = [i for i in val_idx if pd.notna(df.at[i, tag])]
        clf = LogisticRegression(C=10, max_iter=3000).fit(emb[f], df.loc[f, tag])
        vp, vc = predict(clf, emb[v], tag)
        thresholds[tag] = lowest_threshold(vp, vc, truth(df.loc[v], tag).values)

        # 2. Apply to test with the production model
        tp, tc = predict(probes[tag], emb[test.index], tag)
        th = thresholds[tag] if thresholds[tag] is not None else 1.01
        accepted = pd.Series(tc >= th, index=test.index)
        accepted_all &= accepted
        labelled = test[tag].notna().values
        t_true = truth(test, tag).values
        ok = (tp == t_true) & labelled
        acc_mask = accepted.values & labelled
        report[tag] = {
            "threshold": thresholds[tag],
            "auto_accepted": accepted.mean(),
            "accuracy_auto_accepted": ok[acc_mask].sum() / acc_mask.sum(),
            "human_review": 1 - accepted.mean(),
            "accuracy_all": ok[labelled].mean(),
        }
        curves[tag] = curve(tp[labelled], tc[labelled], t_true[labelled])
        print(f"{tag}: threshold {thresholds[tag]}, auto {report[tag]['auto_accepted']:.1%}, "
              f"acc {report[tag]['accuracy_auto_accepted']:.1%}")

    # Per product: every tag auto-accepted -> no human needed
    all_right = pd.Series(True, index=test.index)
    for tag in TAGS:
        tp, _ = predict(probes[tag], emb[test.index], tag)
        all_right &= (tp == truth(test, tag).values) | test[tag].isna().values
    report["products"] = {
        "fully_auto": accepted_all.mean(),
        "fully_auto_all_tags_right": all_right[accepted_all].mean(),
        "needs_review": 1 - accepted_all.mean(),
        "n_test": len(test),
    }
    print("products fully auto:", f"{accepted_all.mean():.1%}",
          "all tags right among them:", f"{all_right[accepted_all].mean():.1%}")

    (ROOT / "models" / "thresholds.json").write_text(json.dumps(
        {"target_accuracy": TARGET, "colour_judged_on": "groups", "thresholds": thresholds}, indent=2))
    (ROOT / "evals" / "review.json").write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for tag, label, colour in [("subCategory", "subCategory", "#1f77b4"), (COLOUR, "colour (groups)", "#d62728")]:
        c = curves[tag]
        ax.plot(100 * c["coverage"], 100 * c["accuracy"], color=colour, label=label)
        r = report[tag]
        ax.scatter(100 * r["auto_accepted"], 100 * r["accuracy_auto_accepted"], color=colour, zorder=3)
        ax.annotate(f"threshold {r['threshold']:.2f}: {r['auto_accepted']:.0%} auto-accepted",
                    (100 * r["auto_accepted"], 100 * r["accuracy_auto_accepted"]),
                    textcoords="offset points", xytext=(-10, -18), ha="right", fontsize=8, color=colour)
    ax.axhline(100 * TARGET, color="grey", linestyle="--", linewidth=1)
    ax.text(2, 100 * TARGET + 0.4, "95% target", fontsize=8, color="grey")
    ax.set_xlabel("% of products auto-accepted")
    ax.set_ylabel("Accuracy of auto-accepted (%)")
    ax.set_title("Coverage vs. accuracy on the test set (CLIP + classifier)", fontsize=10)
    ax.set_xlim(0, 101)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "coverage_vs_accuracy.png", dpi=150)


if __name__ == "__main__":
    main()
