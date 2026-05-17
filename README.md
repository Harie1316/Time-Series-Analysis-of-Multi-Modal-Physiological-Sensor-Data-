# Time-Series Analysis of Multi-Modal Physiological Sensor Data

Early prediction of sepsis from multi-channel ICU sensor data, comparing classical
time-series methods, tabular machine learning, and deep sequence models across four
axes: **discrimination, clinical utility, calibration, and inference latency**.

Dataset: [PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/)
— 40,336 ICU patient records, 40 channels (8 vitals, 26 labs, 6 demographics),
hourly sampling, sepsis onset labels shifted 6 hours early for prospective prediction.

> **Motivation / transfer.** The methods here generalise to any multi-channel
> physiological monitoring problem that produces irregularly sampled sensor
> timecourses requiring real-time state-change detection — for example
> organ-on-chip platforms emitting TEER, oxygen, and cytokine readouts.

---

## Problem framing

Predict, at each hour *t* of a patient's ICU stay, whether sepsis will onset within
the next 6 hours — using **only data from hours ≤ t** (a strictly causal task).
The label is per-hour and the dataset is highly imbalanced (~1.8% positive hours;
7.27% of patients are ever septic).

Models are scored on the **official PhysioNet 2019 utility metric** (normalised so a
perfect classifier = 1.0, an inactive classifier = 0.0), alongside AUROC and average
precision.

---

## Results

All figures are **test-set**, computed with the corrected per-patient scoring
(see *A note on the notebook* below). Confidence intervals are 95%, from 500
patient-level bootstrap resamples.

| Model | Test AUC (95% CI) | Test Utility (95% CI) | Recalibrated Brier |
|---|---|---|---|
| Kalman filter (innovations) | 0.617 [0.596, 0.638] | 0.103 [0.076, 0.133] | — |
| ARIMA (residuals) | 0.653 [0.634, 0.674] | 0.113 [0.069, 0.161] | — |
| Logistic regression (238 feat) | 0.737 [0.720, 0.756] | 0.245 [0.199, 0.292] | — |
| Gradient boosting (238 feat) | 0.773 [0.755, 0.790] | 0.295 [0.243, 0.341] | 0.106 (raw) |
| **LSTM** (causal) | **0.824 [0.807, 0.843]** | **0.455 [0.404, 0.502]** | **0.016** |
| **Transformer** (causal) | **0.829 [0.811, 0.845]** | **0.450 [0.395, 0.498]** | **0.016** |

Inference latency (single sequence, T4 GPU): **LSTM 1.84 ms** vs
**Transformer 2.22 ms** median — a 1.21× ratio.

### Findings

1. **A three-tier ladder.** Performance separates cleanly into classical methods
   (utility ≈ 0.10), tabular ML (≈ 0.25–0.30), and sequence models (≈ 0.45). The
   gaps *between* tiers are confirmed by non-overlapping confidence intervals.

2. **LSTM and Transformer are statistically indistinguishable.** Their AUC, utility,
   and calibration confidence intervals overlap almost entirely. Within the classical
   and tabular tiers, Kalman ≈ ARIMA and logistic ≈ GBM (overlapping CIs) — these are
   reported as comparable, not ranked.

3. **The LSTM is the recommended model.** Given the three-way tie on every quality
   axis, the LSTM wins on cost: 1.21× lower latency, fewer parameters (259k vs 419k),
   simpler architecture. The Transformer's O(L²) attention buys no measurable gain at
   this sequence length.

4. **Class-imbalance weighting breaks calibration — and a failed fix diagnosed why.**
   Loss weighting (`pos_weight ≈ 54`), required to learn the rare positive class,
   left the sequence models severely overconfident (Brier ≈ 0.16). Temperature
   scaling did *not* help (T ≈ 1.0) — and that failure was informative: it showed the
   miscalibration was a base-rate *shift*, not logit overconfidence. Platt and
   isotonic recalibration, which correct the intercept, reduced Brier ~10× to ≈ 0.016
   with **no change to AUC**.

---

## Method highlights

- **Strictly causal pipeline.** Forward-fill imputation (past only); leading gaps
  and normalisation statistics from the training split only — no future leakage.
- **Patient-level stratified splits** (70/15/15), preserving the 7.27% sepsis rate
  in every split. Splitting by row would leak a patient across splits.
- **Missingness as signal.** Each of 34 physiological channels is represented by
  three features — value, a binary measured/not-measured mask, and hours-since-last-
  measurement — giving a 102-channel input (the GRU-D representation).
- **Causal sequence models.** Unidirectional LSTM and a Transformer with an
  upper-triangular attention mask — a bidirectional LSTM or unmasked attention would
  let hour *t* see the future.
- **Honest baselines.** ARIMA and Kalman are used as forecasting / state-estimation
  models whose residuals and innovations feed a classifier — not strawmanned into
  direct classifiers.
- **Official metric.** Utility is scored with PhysioNet's published
  `evaluate_sepsis_score.py`, not a reimplementation.

---

## Repository contents

```
Time_Series_Analysis_of_Multi_Modal_Physiological_Sensor_Data.ipynb   # full pipeline
README.md
```

The notebook runs end-to-end on Google Colab (free-tier T4). It downloads the
dataset, builds features, trains all six models, and produces every figure and
table above.

---

## A note on the notebook

The notebook preserves the full analysis **including a bug that was found and
fixed mid-project**. An early per-patient scoring routine misaligned predictions
with labels for patients whose stay exceeded the 200-hour truncation cap. This
produced two invalid intermediate results — utility scores above 1.0, and bootstrap
baseline AUCs collapsed to ≈ 0.5.

**The corrected results are the ones reported above and in notebook cells 31–32.**
The earlier cells (26–29) are retained deliberately, as a record of the debugging
process. When reading the notebook, treat cells 31 onward as authoritative.

---

## Limitations

- Single dataset (PhysioNet 2019); generalisation to other cohorts is untested.
- Sequences truncated at 200 hours (~99th percentile of stays); the tails of a few
  long stays are excluded, applied uniformly across all models.
- Hyperparameters were lightly tuned, not exhaustively searched.
- The reported numbers reflect the corrected scoring; see the note above.

---

## Reproducing

Open the notebook in Google Colab, set the runtime to GPU (T4 is sufficient), and
run all cells top to bottom. A random seed of 42 is fixed throughout, though minor
GPU non-determinism may shift the last decimal.
