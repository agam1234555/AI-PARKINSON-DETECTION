import os
import tempfile

import streamlit as st

from utils import EYE_WEIGHT, VOICE_WEIGHT, eye_ranges, multimodal_prediction
from voice import VoiceError

st.set_page_config(page_title="Parkinson's voice and eye screening", page_icon="🎙️", layout="centered")

st.title("Voice and eye screening for Parkinson's")
st.write("Upload a steady 'aaah' and enter six eye measurements. The app scores each one and combines them.")
st.warning("Student research project. It cannot diagnose anyone. In tests on new people the voice score was only "
           "slightly better than guessing.")

st.subheader("Voice")
recorded = st.audio_input("Record an 'aaah' for about five seconds")
uploaded = st.file_uploader("Or upload a recording", type=["wav", "mp3", "flac"])
audio = uploaded or recorded

st.subheader("Eye movement")
st.caption("Starts at the average of the training data, in that data's own units.")
cols = st.columns(2)
eye = [cols[i % 2].number_input(name, min_value=0.0, value=round(float(mean), 1), step=round(float(sd) / 10, 1))
       for i, (name, mean, sd) in enumerate(eye_ranges())]

if st.button("Run analysis", type="primary"):
    if audio is None:
        st.error("Please record or upload a voice file first.")
        st.stop()
    suffix = os.path.splitext(audio.name or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio.getvalue())
    try:
        result = multimodal_prediction(tmp.name, eye)
    except VoiceError as e:
        st.error(str(e))
        st.stop()
    finally:
        os.remove(tmp.name)

    st.subheader("Result")
    a, b, c = st.columns(3)
    a.metric("Voice score", f"{result['voice']:.0%}")
    b.metric("Eye score", f"{result['eye']:.0%}")
    c.metric("Combined score", f"{result['score']:.0%}")
    st.progress(result["score"])
    st.write(f"Combined = {VOICE_WEIGHT:.0%} voice + {EYE_WEIGHT:.0%} eye. "
             + ("This is above the 50% line, so the pattern is closer to the Parkinson's group."
                if result["raised"] else "This is below the 50% line, so the pattern is closer to the healthy group."))
    with st.expander("Voice measurements"):
        st.dataframe(result["features"].T.rename(columns={0: "Measured"}))
