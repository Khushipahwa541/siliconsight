# Interview walkthrough — SiliconSight

## 90-second pitch

“I worked on physical design and tape-out-oriented VLSI projects, and wanted to demonstrate ML in a problem I actually understand. SiliconSight is a prototype for prioritizing paths that may violate timing. It predicts a risk score and separately estimates slack from 12 early-design features. Rather than leaking information by randomly splitting similar paths, it holds out complete design groups. I benchmarked simple and nonlinear models, selected by validation average precision and picked the operating threshold with F2. I exported the trained parameters into a standalone browser demo and a REST API. The current benchmark uses a synthetic physics-inspired generator; the next phase is validating on real open-source STA reports. I would not claim the current numbers are tape-out-ready.”

Adapt this in your own words, and only claim work you understand and can reproduce. Disclose AI-assisted implementation if required or asked.

## Three-minute demo

1. Start on Risk simulator. Explain the 12 inputs and that actual slack is unavailable at prediction time.
2. Load High risk. Contrast the risk and predicted slack with the separately shown synthetic outcome.
3. Increase clock period and show the model's response. Explain latency/frequency trade-offs, not a free chip improvement.
4. Switch to Model evaluation. Explain why average precision and recall matter, and why models are selected on validation, not the test set.
5. Point to the group split and independent regression metric. Open Methodology to explain synthetic-data limits.
6. If asked to prove it is executable, run `python -m unittest discover -s tests -v` and batch inference.

## Likely technical questions

**Why not random splitting?** Paths from the same design share design-level factors, so random row splitting can overestimate generalization. Use disjoint design IDs. In real data, also hold out related design families.

**Why F2?** Missing a violation candidate may be more costly than triaging a false alert. F2 makes recall relatively more important. Production thresholds require a validated cost function and engineering signoff.

**Why average precision rather than accuracy?** Class imbalance can make accuracy deceptively high; AP summarizes ranking quality across precision–recall trade-offs.

**Why benchmark logistic regression?** It is simple and interpretable. More complex models should only be adopted when validation evidence justifies them. Standardization is fitted on train only.

**Why a separate regressor?** Risk is a classification quantity; slack magnitude supports prioritization. The two independent outputs can disagree near the boundary.

**Is risk the actual probability of a silicon failure?** No. It is an estimated probability of a negative synthetic setup-slack label. Reliability on this held-out distribution does not prove real-world calibration.

**How does inference work offline?** Linear scoring or exported gradient-boosted tree traversal followed by a sigmoid for classifier logits; the slack ensemble adds its tree contributions. No training framework or cloud model is needed in the HTML.

**What if the user changes temperature?** Show the local model response only. Inputs may be correlated, and a one-feature perturbation is not necessarily physically feasible.

**What is data leakage here?** Using simulated slack, the violation label, post-route information unavailable at predictor time, preprocessing fitted on test, or duplicate/related designs across partitions.

**What would you do next?** Collect authorized PDK-based design data at defined flow stages, match early path features to real post-route slack labels, assess domain shift and false negatives, and compare with a physics-based engineering baseline.

## Résumé bullets (edit to what you actually did and verified)

- Developed a reproducible ML prototype for early timing-path triage using group-disjoint train/validation/test splits, a baseline comparison and validation-selected operating threshold.
- Packaged a portable classification/regression inference engine with an offline dashboard, input validation, batch CSV and optional FastAPI service.
- Evaluated on synthetic held-out designs with PR-AUC/AP, recall, precision, confusion matrix and slack regression errors; documented limitations and a roadmap to real STA validation.

## Before sharing

Run the training pipeline, inspect the scripts, reproduce the evaluation, and be comfortable explaining every feature and result. Add your own name and any personal VLSI-specific enhancements only after you can explain them. Do not imply that synthetic examples were actual fabricated chips.
