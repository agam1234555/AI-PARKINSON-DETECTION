import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils  # noqa: E402
from voice import FEATURES, VoiceError, extract_voice_features  # noqa: E402

RATE = 22050


def vowel(path, f0=120.0, shake=0.0, noise=0.002, seconds=3.0, amp_shake=0.0):
    """A buzzing tone whose pitch and loudness can be made unsteady, cycle by cycle."""
    rng = np.random.default_rng(0)
    out = []
    while sum(map(len, out)) < seconds * RATE:
        n = int(round(RATE / (f0 * (1 + shake * rng.standard_normal()))))
        phase = 2 * np.pi * np.arange(n) / n
        out.append((1 + amp_shake * rng.standard_normal()) * sum(np.sin(k * phase) / k for k in range(1, 12)))
    x = 0.2 * np.concatenate(out)
    sf.write(path, x + noise * rng.standard_normal(len(x)), RATE)
    return path


@pytest.fixture
def wav(tmp_path):
    return tmp_path / "a.wav"


def test_same_file_gives_the_same_answer(wav):
    """The first version filled eight features with random numbers, so the score changed on every click."""
    vowel(wav)
    assert utils.predict_voice(wav)[0] == utils.predict_voice(wav)[0]


@pytest.mark.parametrize("f0", [110, 210])
def test_pitch_is_measured(wav, f0):
    x = extract_voice_features(vowel(wav, f0=f0)).iloc[0]
    assert x["MDVP:Flo(Hz)"] <= x["MDVP:Fo(Hz)"] <= x["MDVP:Fhi(Hz)"]
    assert x["MDVP:Fo(Hz)"] == pytest.approx(f0, rel=0.02)


def test_unsteady_voice_raises_jitter_and_shimmer(tmp_path):
    steady = extract_voice_features(vowel(tmp_path / "s.wav")).iloc[0]
    shaky = extract_voice_features(vowel(tmp_path / "x.wav", shake=0.015, amp_shake=0.08)).iloc[0]
    for name in ("MDVP:Jitter(%)", "MDVP:RAP", "MDVP:PPQ", "MDVP:Shimmer", "Shimmer:APQ3", "MDVP:APQ"):
        assert shaky[name] > 2 * steady[name], name


def test_noise_lowers_hnr(tmp_path):
    clean = extract_voice_features(vowel(tmp_path / "c.wav", noise=0.001)).iloc[0]
    noisy = extract_voice_features(vowel(tmp_path / "n.wav", noise=0.05)).iloc[0]
    assert noisy["HNR"] < clean["HNR"] - 5 and noisy["NHR"] > clean["NHR"]


def test_units_match_the_training_data(wav):
    """Jitter was once multiplied by 100, which put it 100 times outside the training range."""
    x = extract_voice_features(vowel(wav, shake=0.005))
    assert x["MDVP:Jitter(%)"][0] < 0.04
    assert x["Jitter:DDP"][0] == pytest.approx(3 * x["MDVP:RAP"][0], rel=1e-3)
    assert list(x.columns) == FEATURES


def test_bad_recordings_are_refused(wav):
    sf.write(wav, np.zeros(RATE * 3), RATE)
    with pytest.raises(VoiceError, match="voiced"):
        extract_voice_features(wav)
    vowel(wav, seconds=0.4)
    with pytest.raises(VoiceError, match="too short"):
        extract_voice_features(wav)
    wav.write_bytes(b"not audio")
    with pytest.raises(VoiceError, match="could not be read"):
        extract_voice_features(wav)


def test_eye_score_and_fusion():
    average = [m for _, m, _ in utils.eye_ranges()]
    assert 0 <= utils.predict_eye(average) <= 1
    assert utils.fuse(1, 0) == pytest.approx(0.6) and utils.fuse(0, 1) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        utils.predict_eye([1, 2])
    with pytest.raises(ValueError):
        utils.predict_eye([float("nan")] * 6)
