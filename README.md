# Parkinson's screening from voice and eye movement

[![Test and deploy](https://github.com/agam1234555/AI-PARKINSON-DETECTION/actions/workflows/pages.yml/badge.svg)](https://github.com/agam1234555/AI-PARKINSON-DETECTION/actions/workflows/pages.yml)

A student research project that scores two easy-to-collect signals, a held "aaah" and eye movement, and combines them into one screening score.

**[Try the live demo](https://agam1234555.github.io/AI-PARKINSON-DETECTION/)**. It runs in your browser.

**[Open the live server version](https://ai-parkinson-detection-bdtaf6ax9hyzmubhnxwd9c.streamlit.app/)**. This one runs the Python app: recordings you add there are uploaded to Streamlit's server and analysed on it, and the app deletes its temporary copy after the analysis. If the app is asleep, click the button on the page to wake it.

> [!WARNING]
> This is not a medical test. On people it has never heard, the voice model is only a little better than guessing.

![Demo page: pick a voice, move the eye measurements, see the combined score](docs/demo.png)

**Stack:** Python, Praat through Parselmouth, scikit-learn, Streamlit, plain JavaScript for the demo, pytest, GitHub Actions, live demo on GitHub Pages. 10 tests.

## Contents

1. [What it does](#1-what-it-does)
2. [Results](#2-results)
3. [What was wrong with the first version](#3-what-was-wrong-with-the-first-version)
4. [How it works](#4-how-it-works)
5. [Run it locally](#5-run-it-locally)
6. [Project structure](#6-project-structure)
7. [Limits](#7-limits)
8. [Interview cheat sheet](#8-interview-cheat-sheet)
9. [References](#9-references)

## 1. What it does

- **Voice.** Measures 16 properties of a recording with Praat, such as pitch, shakiness and noise, and scores them.
- **Eye movement.** Scores six measurements: blinks, fixations and saccades.
- **Combined score.** 60% voice and 40% eye.
- **Refuses bad input.** Silence, very short clips and files that are not audio get a clear message, not a score.

## 2. Results

### Voice

UCI Parkinson's dataset [1]: 195 recordings of 32 people, 24 with Parkinson's. Mean of five repeats of 5-fold cross-validation.

| Model | Split | AUROC | Balanced accuracy | Finds Parkinson's | Clears healthy |
|---|---|---:|---:|---:|---:|
| Random forest, 22 features | by recording | 0.95 | 85% | 97% | 73% |
| Random forest, 22 features | **by person** | 0.76 | 63% | 91% | 34% |
| Logistic regression, 16 features (used) | by recording | 0.82 | 70% | 67% | 73% |
| **Logistic regression, 16 features (used)** | **by person** | **0.69** | **60%** | **70%** | **50%** |

Each person has about six recordings. If they are spread over training and test, the model can recognise the person instead of the disease, and the score looks great. **Splitting by person is the fair test**, and it is the number to trust. This problem is well known in health machine learning [2].

Reproduce it with `python train_voice.py`. Results are saved in [`models/voice_metrics.json`](models/voice_metrics.json).

### Eye movement

A calibrated random forest got 83.8% accuracy (503 of 600) and AUROC 0.91 on a 70/30 split.

| Confusion matrix | ROC curve | Feature importance |
|---|---|---|
| ![Confusion matrix](docs/eye_confusion_matrix.png) | ![ROC curve](docs/eye_roc_curve.png) | ![Feature importance](docs/eye_feature_importance.png) |

The eye data is not in this repository, so these figures cannot be reproduced here. It is also not known whether that split kept each person on one side. After the voice result above, treat them with care.

## 3. What was wrong with the first version

I went back over the code and rebuilt the voice part. These were the problems:

| Problem | Effect | Fix |
|---|---|---|
| 8 of 11 voice features were random numbers | The same file got a different score each time | Measure them, or leave them out |
| Jitter and shimmer calls to Praat always failed | Pitch was the only thing really measured | Correct calls, checked with synthetic voices |
| Jitter was multiplied by 100 | It was far outside the training range | Same units as the data, with a test |
| Missing features were filled with 0 | An all-average input scored 99% Parkinson's | Refuse to score instead |
| "Severity" came almost entirely from one feature | The dataset has no severity labels, so it meant nothing | Removed |
| Accuracy was measured by recording | It looked much better than it is | Split by person |

The new model scores lower than the old one, because it only uses what it can really measure.

## 4. How it works

```mermaid
flowchart LR
  A[Recording] --> P[Praat<br/>16 measurements] --> V[Logistic regression] --> F[60% voice + 40% eye]
  E[6 eye measurements] --> R[Calibrated random forest] --> F
  F --> S[Screening score]
```

The UCI data has six more voice measures (RPDE, DFA, spread1, spread2, D2, PPE). Praat does not provide them, so the model does not use them.

The demo page uses the same eye model, exported to JavaScript. Its voice model is trained without the six sample people, so what you see are real predictions, including two mistakes. A test checks that Python and JavaScript agree.

## 5. Run it locally

Python 3.10 to 3.13. No keys or accounts.

```bash
git clone https://github.com/agam1234555/AI-PARKINSON-DETECTION.git
cd AI-PARKINSON-DETECTION
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest`. Demo page: `python web/build.py`, then serve `dist-web/`.

## 6. Project structure

```
app.py            Streamlit app
voice.py          voice measurements
utils.py          loads the models, combines the scores
train_voice.py    trains and evaluates the voice model
data/             UCI voice measurements
models/           saved models and voice results
web/              browser demo
tests/            tests
```

## 7. Limits

- Only 8 healthy people are in the voice data, so every voice figure is uncertain.
- The training data was measured with other software (MDVP) and good microphones. Phone recordings may score differently.
- The voice and eye models come from different people. The 60/40 weights were chosen by hand, and the combined score has never been tested on people with both measurements.

**Next step:** a larger voice dataset with one label per person, and eye data that keeps track of who is who.

## 8. Interview cheat sheet

**Why split by person?** Each person has about six recordings. With some in training and some in test, the model can recognise the person, not the disease.

**Why report balanced accuracy?** 24 of the 32 people have Parkinson’s, so always saying “Parkinson’s” would already look 75% accurate.

**Why logistic regression?** With 32 people, a simple model is harder to overfit, and its reasons can be shown.

**Why did the score fall after the rebuild?** The first version used random numbers for most voice features and an easier test.

## 9. References

1. Little, M. A., McSharry, P. E., Roberts, S. J., Costello, D. A. E. and Moroz, I. M. (2007). Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection. *BioMedical Engineering OnLine*, 6:23. Data: [UCI Machine Learning Repository](https://doi.org/10.24432/C59C74), CC BY 4.0.
2. Saeb, S., Lonini, L., Jayaraman, A., Mohr, D. C. and Kording, K. P. (2017). The need to approximate the use-case in clinical machine learning. *GigaScience*, 6(5).
3. Boersma, P. and Weenink, D. Praat: doing phonetics by computer. [praat.org](https://www.praat.org), used through [Parselmouth](https://github.com/YannickJadoul/Parselmouth).
