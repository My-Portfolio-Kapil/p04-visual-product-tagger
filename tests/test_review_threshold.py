import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from review_threshold import lowest_threshold  # noqa: E402


def test_lowest_threshold_that_reaches_95_percent():
    # 20 confident right answers, 2 wrong ones at 0.3 and 0.5.
    # Above 0.30 only the 0.5 one is left: 20 of 21 right = 95.2%
    conf = np.array([0.9] * 20 + [0.3, 0.5])
    pred = np.array(["a"] * 22)
    true = np.array(["a"] * 20 + ["b", "b"])
    assert lowest_threshold(pred, conf, true) == 0.31


def test_already_accurate_tag_needs_no_threshold():
    pred = true = np.array(["a"] * 10)
    assert lowest_threshold(pred, np.full(10, 0.4), true) == 0.0


def test_never_accurate_enough():
    assert lowest_threshold(np.array(["a", "a"]), np.array([0.99, 0.99]), np.array(["b", "a"])) is None
