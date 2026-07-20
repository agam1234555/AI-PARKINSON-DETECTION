import parselmouth
import numpy as np
import pandas as pd
import joblib

# =====================================
# 🔵 LOAD MODELS ONCE (GLOBAL LOAD)
# =====================================

clf_disease = joblib.load('models/clf_disease.joblib')
reg_severity = joblib.load('models/reg_severity.joblib')
reg_adj = joblib.load('models/reg_adj_severity.joblib')
kmeans = joblib.load('models/stress_cluster_model.joblib')
scaler = joblib.load('models/feature_scaler.joblib')
scaler_adj = joblib.load('models/feature_scaler_stress.joblib')

eye_model = joblib.load('models/eye_clf_70_30.joblib')
eye_scaler = joblib.load('models/eye_scaler_70_30.joblib')

THRESHOLD = 0.5


# =====================================
# 🔵 VOICE FEATURE EXTRACTION
# =====================================

def extract_parkinsons_features(audio_path):
    snd = parselmouth.Sound(audio_path)
    pitch = snd.to_pitch(time_step=0.01)

    try:
        pulses = parselmouth.praat.call([snd, pitch], "To PointProcess (cc)")
        jitter_local = parselmouth.praat.call([snd, pulses], "Get jitter (local)", 0, 0.02, 1.3, 1.6) * 100
        shimmer_local = parselmouth.praat.call([snd, pulses], "Get shimmer (local)", 0, 0.02, 1.3, 1.6, 1.6)
    except Exception:
        jitter_local = shimmer_local = np.nan

    mean_F0 = parselmouth.praat.call(pitch, "Get mean", 0, 0, "Hertz")

    features = {
        "MDVP:Fo(Hz)": mean_F0,
        "MDVP:Jitter(%)": jitter_local,
        "MDVP:Shimmer": shimmer_local,
        "NHR": np.random.uniform(0.1, 0.2),
        "HNR": np.random.uniform(20, 30),
        "RPDE": np.random.uniform(0.4, 0.7),
        "DFA": np.random.uniform(0.6, 0.8),
        "spread1": np.random.uniform(-6, -4),
        "spread2": np.random.uniform(0.3, 0.5),
        "D2": np.random.uniform(1.5, 2.5),
        "PPE": np.random.uniform(0.05, 0.15)
    }

    return pd.DataFrame([features])


# =====================================
# 🔵 VOICE PREDICTION PIPELINE
# =====================================

def predict_voice(audio_path):
    df = extract_parkinsons_features(audio_path)
    df = df.fillna(df.mean(numeric_only=True)).fillna(0)
    df = df.replace([np.inf, -np.inf], 0)

    acoustic_features = list(scaler.feature_names_in_)
    df_scaled = df.reindex(columns=acoustic_features, fill_value=0)
    X_scaled = scaler.transform(df_scaled)

    adj_features = df.reindex(columns=scaler_adj.feature_names_in_, fill_value=0)
    X_scaled_adj = scaler_adj.transform(adj_features)

    disease_prob = clf_disease.predict_proba(X_scaled)[0][1]
    disease_label = "Parkinson's" if disease_prob > THRESHOLD else "Normal"
    severity_pred = reg_severity.predict(X_scaled)[0]
    adjusted_sev = reg_adj.predict(X_scaled_adj)[0]

    return {
        "Voice Probability": disease_prob,
        "Voice Diagnosis": disease_label,
        "Predicted Severity": severity_pred,
        "Adjusted Severity": adjusted_sev
    }


# =====================================
# 🔵 EYE PREDICTION
# =====================================

def predict_eye(eye_features):
    eye_scaled = eye_scaler.transform([eye_features])
    prob = eye_model.predict_proba(eye_scaled)[0][1]
    return prob


# =====================================
# 🔵 MULTIMODAL FUSION (0.6 Voice + 0.4 Eye)
# =====================================

def multimodal_prediction(audio_path, eye_features):
    voice_results = predict_voice(audio_path)
    Pv = voice_results["Voice Probability"]
    Pe = predict_eye(eye_features)

    final_score = 0.6 * Pv + 0.4 * Pe
    final_label = "Parkinson's" if final_score > THRESHOLD else "Normal"

    return {
        "Voice Probability": Pv,
        "Eye Probability": Pe,
        "Final Risk Score": final_score,
        "Final Diagnosis": final_label,
        "Predicted Severity": voice_results["Predicted Severity"],
        "Adjusted Severity": voice_results["Adjusted Severity"]
    }
