"""Voice measurements (Praat) and the voice model.

Every feature here is measured from the recording. The UCI data also has six non-linear measures
(RPDE, DFA, spread1, spread2, D2, PPE). Praat does not provide them, so the model does not use them.
"""
import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

FEATURES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "MDVP:APQ", "Shimmer:DDA",
    "NHR", "HNR",
]
F0_MIN, F0_MAX = 75, 500  # Hz, covers adult voices
MIN_VOICED_SECONDS = 1.0


class VoiceError(ValueError):
    """The recording cannot be measured. The message is safe to show to the user."""


def extract_voice_features(path) -> pd.DataFrame:
    """Measures a sustained vowel ("aaah"). Raises VoiceError instead of guessing a missing value."""
    try:
        sound = parselmouth.Sound(str(path))
    except parselmouth.PraatError as e:
        raise VoiceError("This file could not be read as audio.") from e
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    if sound.duration < MIN_VOICED_SECONDS:
        raise VoiceError("The recording is too short. Please hold an 'aaah' for at least two seconds.")

    pitch = sound.to_pitch_ac(pitch_floor=F0_MIN, pitch_ceiling=F0_MAX)
    f0 = pitch.selected_array["frequency"]
    f0 = f0[f0 > 0]
    if len(f0) * pitch.time_step < MIN_VOICED_SECONDS:
        raise VoiceError("Not enough voiced sound was found. Please hold a steady 'aaah' for at least two seconds.")

    pulses = call([sound, pitch], "To PointProcess (cc)")
    period = (0, 0, 0.0001, 0.02, 1.3)  # whole file, shortest and longest period, largest period factor
    jitter = lambda kind: call(pulses, f"Get jitter ({kind})", *period)  # noqa: E731
    shimmer = lambda kind: call([sound, pulses], f"Get shimmer ({kind})", *period, 1.6)  # noqa: E731

    harmonicity = sound.to_harmonicity_cc(minimum_pitch=F0_MIN).values
    harmonicity = harmonicity[harmonicity > -200]  # -200 marks frames without voice
    values = [
        f0.mean(), f0.max(), f0.min(),
        # UCI's "Jitter(%)" column holds a fraction (0.006 means 0.6%), which is also what Praat returns.
        jitter("local"), jitter("local, absolute"), jitter("rap"), jitter("ppq5"), jitter("ddp"),
        shimmer("local"), shimmer("local_dB"), shimmer("apq3"), shimmer("apq5"), shimmer("apq11"), shimmer("dda"),
        np.mean(10 ** (-harmonicity / 10)), harmonicity.mean(),
    ]
    if not np.all(np.isfinite(values)):
        raise VoiceError("The voice was too irregular to measure. Please try a clearer recording.")
    return pd.DataFrame([values], columns=FEATURES)
