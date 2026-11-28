"""Tag a product photo: CLIP embedding -> one classifier per tag -> label + confidence.

Colour is predicted as a merged group (e.g. Navy Blue and Teal -> Blue) with the
group's summed probability as confidence; that is what the thresholds are tuned on.
"""
import json

import joblib
import numpy as np

from app import clip_model
from app.tags import COLOUR_GROUPS, ROOT, TAGS, colour_group

MODELS = ROOT / "models"
COLOUR = "baseColour"


def load_classifiers():
    """(classifiers per tag, auto-accept threshold per tag)."""
    probes = joblib.load(MODELS / "probe.joblib")
    thresholds = json.loads((MODELS / "thresholds.json").read_text())["thresholds"]
    return probes, thresholds


def predict(clf, X, tag):
    """(prediction, confidence) per row. Colour: best group and its summed probability."""
    proba = clf.predict_proba(X)
    if tag != COLOUR:
        return clf.classes_[proba.argmax(1)], proba.max(1)
    groups = list(COLOUR_GROUPS)
    member = np.array([[colour_group(c) == g for g in groups] for c in clf.classes_], dtype=float)
    gp = proba @ member
    return np.array(groups)[gp.argmax(1)], gp.max(1)


def tag_image(image, model, preprocess, dev, probes, thresholds):
    """One PIL image -> list of {tag, label, confidence, threshold, auto, shade}."""
    emb = clip_model.embed_images(model, preprocess, [image], dev)
    rows = []
    for tag in TAGS:
        label, conf = predict(probes[tag], emb, tag)
        threshold = thresholds[tag] if thresholds[tag] is not None else 1.01
        row = {"tag": tag, "label": str(label[0]), "confidence": float(conf[0]),
               "threshold": threshold, "auto": bool(conf[0] >= threshold), "shade": None}
        if tag == COLOUR:
            shade = str(probes[tag].predict(emb)[0])
            row["shade"] = shade if colour_group(shade) == row["label"] and shade != row["label"] else None
        rows.append(row)
    return rows
