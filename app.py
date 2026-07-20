import streamlit as st
from utils import multimodal_prediction
import tempfile
import os

st.set_page_config(
    page_title="Multimodal Parkinson’s Analyzer",
    page_icon="🧠",
    layout="centered",
)

st.title("🧠 Multimodal Parkinson’s Detection System")

st.markdown(
    "Upload a voice file and enter eye features to compute a weighted Parkinson’s risk score."
)

# -----------------------------
# VOICE INPUT
# -----------------------------
st.subheader("🎙️ Voice Input")
uploaded_file = st.file_uploader("Upload voice file (.wav or .mp3)", type=["wav", "mp3"])

# -----------------------------
# EYE INPUT
# -----------------------------
st.subheader("👁️ Eye Movement Features")

blink_rate = st.number_input("Blink Rate", min_value=0.0)
avg_blink_duration = st.number_input("Average Blink Duration", min_value=0.0)
fixation_duration = st.number_input("Fixation Duration", min_value=0.0)
fixation_variance = st.number_input("Fixation Variance", min_value=0.0)
mean_saccade_velocity = st.number_input("Mean Saccade Velocity", min_value=0.0)
peak_saccade_velocity = st.number_input("Peak Saccade Velocity", min_value=0.0)

eye_features = [
    blink_rate,
    avg_blink_duration,
    fixation_duration,
    fixation_variance,
    mean_saccade_velocity,
    peak_saccade_velocity
]

# -----------------------------
# RUN ANALYSIS
# -----------------------------
if st.button("🔍 Run Analysis"):

    if uploaded_file is None:
        st.error("Please upload a voice file.")
        st.stop()

    if all(v == 0 for v in eye_features):
        st.error("Please enter valid eye feature values.")
        st.stop()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_file.read())
        audio_path = tmp.name

    try:
        results = multimodal_prediction(audio_path, eye_features)

        st.success("✅ Analysis Complete")

        st.subheader("🧾 Results")

        col1, col2 = st.columns(2)
        col1.metric("Voice Probability", f"{results['Voice Probability']:.3f}")
        col2.metric("Eye Probability", f"{results['Eye Probability']:.3f}")

        st.metric("Final Weighted Risk Score", f"{results['Final Risk Score']:.3f}")

        if results["Final Diagnosis"] == "Parkinson's":
            st.error(f"Final Diagnosis: {results['Final Diagnosis']}")
        else:
            st.success(f"Final Diagnosis: {results['Final Diagnosis']}")

        st.divider()

        st.subheader("📊 Severity Estimation")
        st.metric("Predicted Severity", f"{results['Predicted Severity']:.3f}")
        st.metric("Adjusted Severity", f"{results['Adjusted Severity']:.3f}")

        st.progress(float(results["Final Risk Score"]))

    except Exception as e:
        st.error(f"Error: {str(e)}")

    os.remove(audio_path)

st.caption("⚠️ This system is a research prototype and not a clinical diagnostic tool.")
