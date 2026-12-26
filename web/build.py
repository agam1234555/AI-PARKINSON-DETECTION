"""Builds the browser demo into dist-web/: the saved eye model, a voice model, and six people to try.

The six sample people are the first three with and the first three without Parkinson's in the UCI file.
The demo's voice model is trained without them, so their scores are real predictions on new people.

    python web/build.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from train_voice import load_data, make_model  # noqa: E402
from utils import EYE_WEIGHT, THRESHOLD, VOICE_WEIGHT, eye_ranges, load  # noqa: E402
from voice import FEATURES  # noqa: E402

OUT = ROOT / "dist-web"


def sample_people(y, people):
    first = {p: i for i, p in reversed(list(enumerate(people)))}
    order = sorted(first.values())
    return [i for i in order if y[i] == 1][:3] + [i for i in order if y[i] == 0][:3]


def export_eye():
    """Each tree becomes flat arrays: feature (-1 = leaf), threshold or leaf value, left child, right child."""
    feat, val, left, right, forests = [], [], [], [], []
    for member in load("eye_clf_70_30").calibrated_classifiers_:
        roots = []
        for tree in (e.tree_ for e in member.estimator.estimators_):
            base = len(feat)
            roots.append(base)
            leaf = tree.children_left == -1
            share = tree.value[:, 0, 1] / tree.value[:, 0].sum(axis=1)
            feat += np.where(leaf, -1, tree.feature).tolist()
            val += np.where(leaf, share, tree.threshold).tolist()
            left += np.where(leaf, 0, tree.children_left + base).tolist()
            right += np.where(leaf, 0, tree.children_right + base).tolist()
        cal = member.calibrators[0]
        forests.append({"roots": roots, "a": float(cal.a_), "b": float(cal.b_)})
    n = len(feat)
    blob = (np.array(val, "<f8").tobytes() + np.array(left, "<u4").tobytes() + np.array(right, "<u4").tobytes() + np.array(feat, "<i1").tobytes())
    return {"n": n, "forests": forests}, blob


def main():
    df, y, people = load_data()
    picks = sample_people(y, people)
    train = ~np.isin(people, people[picks])
    scaler, clf = make_model().fit(df.loc[train, FEATURES], y[train]).steps
    scaler, clf = scaler[1], clf[1]
    eye, blob = export_eye()
    model = {
        "voice": {"features": FEATURES, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                  "coef": clf.coef_[0].tolist(), "bias": float(clf.intercept_[0])},
        "people": [{"values": df.loc[i, FEATURES].astype(float).tolist(), "parkinsons": bool(y[i])} for i in picks],
        "eye": {**eye, "ranges": [[n, float(m), float(s)] for n, m, s in eye_ranges()]},
        "weights": [VOICE_WEIGHT, EYE_WEIGHT], "threshold": THRESHOLD,
        "metrics": json.loads((ROOT / "models" / "voice_metrics.json").read_text()),
    }
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    (OUT / "model.json").write_text(json.dumps(model, separators=(",", ":")))
    (OUT / "eye.bin").write_bytes(blob)
    for f in ("index.html", "model.js"):
        shutil.copy(ROOT / "web" / f, OUT / f)
    print(f"Built {OUT.name}/ ({len(blob) / 1e6:.1f} MB eye model, {len(picks)} sample people)")


if __name__ == "__main__":
    main()
