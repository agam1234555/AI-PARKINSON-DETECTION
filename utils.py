"""Loads the models and combines the voice and eye scores."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from voice import extract_voice_features

MODELS = Path(__file__).resolve().parent / "models"
THRESHOLD = 0.5
VOICE_WEIGHT, EYE_WEIGHT = 0.6, 0.4

# Order and typical values (mean, standard deviation) of the eye model's training data.
EYE_FEATURES = ["Blink rate", "Average blink duration", "Fixation duration", "Fixation variance",
                "Mean saccade velocity", "Peak saccade velocity"]


@lru_cache(maxsize=None)
def load(name):
    return joblib.load(MODELS / f"{name}.joblib")


def eye_ranges():
    s = load("eye_scaler_70_30")
    return list(zip(EYE_FEATURES, s.mean_, s.scale_))


def predict_voice(audio_path):
    """Returns the voice score and the 16 measurements behind it."""
    features = extract_voice_features(audio_path)
    return float(load("voice_model").predict_proba(features)[0, 1]), features


def predict_eye(eye_features):
    x = np.asarray(eye_features, dtype=float)
    if x.shape != (len(EYE_FEATURES),) or not np.all(np.isfinite(x)):
        raise ValueError(f"Expected {len(EYE_FEATURES)} eye measurements.")
    return float(load("eye_clf_70_30").predict_proba(load("eye_scaler_70_30").transform([x]))[0, 1])


def fuse(voice, eye):
    return VOICE_WEIGHT * voice + EYE_WEIGHT * eye


def multimodal_prediction(audio_path, eye_features):
    voice, features = predict_voice(audio_path)
    eye = predict_eye(eye_features)
    score = fuse(voice, eye)
    return {"voice": voice, "eye": eye, "score": score, "raised": score > THRESHOLD, "features": features}
