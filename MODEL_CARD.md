# Model card — SiliconSight v1.0.0

## Intended use

Educational ML portfolio prototype, to illustrate risk ranking before exact late-stage timing is available. Not validated for real design signoff, PDK-specific estimation, or production decisions. Negative slack is a synthetic **setup** violation label; hold timing and functional correctness are not modeled.

## Training and evaluation

- Dataset: 23,040 generated paths, 144 synthetic designs. Violation prevalence: 20.32%.
- Train: 14,080 paths / 88 designs; validation: 4,320 paths / 27 designs; test: 4,640 paths / 29 designs.
- Validation average precision: logistic regression **95.12%**, boosted classifier **94.44%**, prevalence-only baseline **21.11%**.
- Selected risk model: standardized logistic regression (because it wins on validation AP). Threshold **0.12**, chosen on validation F2.
- Slack model: gradient-boosted regressor with 200 trees; no true slack feature is exposed to either predictor.

### Held-out test results

| Classifier | AP | AUROC | Precision | Recall | F2 |
|---|---:|---:|---:|---:|---:|
| Prevalence baseline | 19.53% | 50.00% | 19.53% | 100.00% | 54.82% |
| Logistic regression | 93.69% | 98.20% | 69.94% | 95.03% | 88.67% |
| Gradient boosting | 93.59% | 98.23% | 67.70% | 96.25% | 88.76% |

Accuracy: 91.06% (selected classifier); Brier score: 0.04282. Test prevalence: 19.53%.

At the selected threshold: true negatives 3,364; false positives 370; false negatives 45; true positives 861. Recall is high by design, at the expense of precision. The selected model misses 45 of 906 generated violations.

Regression: test MAE **2.61 ns**, RMSE **3.29 ns**, R² **0.9394**. Constant training-mean baseline MAE **10.71 ns**.

Metrics illustrate performance on the **synthetic labeling distribution only**. The score is not a probability of hardware failure. In particular, the F2-selected threshold is not portable to a different distribution. Reliability bins are empirical observations on the synthetic test set, not a validation of production risk calibration.

## Caveats

The generator encodes an approximately linear relationship between many features and slack, which favors logistic regression; this is an important interpretation of the result. There is no proof of cross-PDK, real design-family or fabricated-silicon generalization. The regression error may be unacceptable for real timing closure. An input may be within numerical bounds while still out of distribution or physically inconsistent. Real-world deployment would require an independently validated data source, comparison with robust engineering baselines, uncertainty estimates and human STA review.

## Reproducibility

See `artifacts/metrics.json`, `artifacts/split_manifest.json`, `src/generate.py`, and `src/train.py`. Run from the repository root.
