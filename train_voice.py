"""Trains the voice model on the UCI Parkinson's data and measures it honestly.

The data has about six recordings per person. If one person is in both the training and the test set,
the model can recognise the person instead of the disease. So the main score splits by person.

    python train_voice.py
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from voice import FEATURES

ROOT = Path(__file__).resolve().parent
NONLINEAR = ["RPDE", "DFA", "spread1", "spread2", "D2", "PPE"]
REPEATS = 5


def load_data():
    df = pd.read_csv(ROOT / "data" / "parkinsons.data")
    return df, df["status"].to_numpy(), df["name"].str.extract(r"_(S\d+)_")[0].to_numpy()


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))


def evaluate(model, X, y, people, by_person):
    """Mean of five repeats of 5-fold cross-validation."""
    splitter = StratifiedGroupKFold if by_person else StratifiedKFold
    scores = []
    for seed in range(REPEATS):
        cv = splitter(n_splits=5, shuffle=True, random_state=seed)
        p = cross_val_predict(model, X, y, groups=people, cv=cv, method="predict_proba")[:, 1]
        hit = p > 0.5
        scores.append([accuracy_score(y, hit), balanced_accuracy_score(y, hit), roc_auc_score(y, p),
                       recall_score(y, hit), recall_score(y, hit, pos_label=0)])
    names = ["accuracy", "balanced_accuracy", "auroc", "sensitivity", "specificity"]
    return dict(zip(names, np.mean(scores, axis=0).round(3).tolist()))


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    df, y, people = load_data()
    forest = RandomForestClassifier(n_estimators=100, min_samples_split=5, random_state=42, n_jobs=-1)
    result = {
        "recordings": len(df), "people": len(set(people)), "share_with_parkinsons": round(float(y.mean()), 3),
        "models": {
            "Random forest, 22 features (original design)": {
                "split_by_recording": evaluate(forest, df[FEATURES + NONLINEAR], y, people, False),
                "split_by_person": evaluate(forest, df[FEATURES + NONLINEAR], y, people, True)},
            "Logistic regression, 16 measured features (used)": {
                "split_by_recording": evaluate(make_model(), df[FEATURES], y, people, False),
                "split_by_person": evaluate(make_model(), df[FEATURES], y, people, True)},
        },
    }
    joblib.dump(make_model().fit(df[FEATURES], y), ROOT / "models" / "voice_model.joblib")
    (ROOT / "models" / "voice_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
