# SiliconSight — ML for early timing-risk triage

**A reproducible ML engineering portfolio project combining tabular classification, slack regression, group-aware benchmarking, what-if analysis, REST inference and an offline interactive dashboard.**

> Research prototype. All data and timing labels are synthetic, not actual OpenSTA, OpenLane or extracted silicon results. The risk scores are not signoff predictions. Do not use them for real tape-out decisions.

## Start in under one minute

1. Open `SiliconSight.html` in Chrome, Firefox or Edge. No dependencies, GPU, login or web server required.
2. Choose **Low risk**, **Borderline**, or **High risk** to load a held-out sample. The panel shows the generated label separately from the prediction.
3. Change clock period or estimated path length. Observe the predicted risk, independent slack estimate and one-variable sensitivity.
4. Inspect **Model evaluation** for the actual held-out metrics. **Methodology** explains the limitations.

### Reproduce the model (Python 3.10+)

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
python -m src.build_dashboard
python -m unittest discover -s tests -v
python -m src.inference
```

Training runs on CPU. No external dataset downloads are needed. Exact floating-point results can vary slightly across library/platform versions. To score many paths, use the strict input schema and batch scorer:

```bash
python -m src.batch data/example_input.csv predictions.csv
```

### Optional REST API

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for Swagger UI.

- `GET /health` — model version and service health
- `GET /schema` — required fields and ranges
- `GET /metrics` — frozen benchmark results
- `POST /predict` — one JSON object containing all 12 numeric inputs

Example body:

```json
{"logic_depth":18,"fanout":12,"wire_mm":2.2,"utilization":72,"slew_ns":1.4,"cap_ff":95,"clock_ns":30,"voltage":1.8,"temp_c":65,"via_count":32,"cross_macro":1,"corner":0}
```

## Problem and approach

Static timing analysis is essential for chip implementation, but engineers may want a fast ranking of candidate paths before final post-route parasitics are available. SiliconSight models a **synthetic scenario** in which an early path feature vector is used to estimate the chance that simulated slack is negative, and separately estimate its magnitude.

The simulator uses a simplified physics-inspired surrogate:
`slack = clock period − gate delay − estimated route delay − setup/clock allowance − residual`.

Gate delay has fanout, capacitance, slew and depth terms multiplied by voltage/temperature/process factors. Interconnect delay has wire-length and congestion interactions. Samples within a design share hidden delay and design characteristics to mimic grouped dependence. Random residual noise makes perfect inference impossible. These constants are educational choices, not PDK characterizations.

### Data dictionary

| Feature | Meaning | Units / encoding |
| --- | --- | --- |
| logic_depth | Number of logic stages | integer |
| fanout | Peak load count | integer |
| wire_mm | Estimated aggregate path wire | mm |
| utilization | Estimated core utilization | % |
| slew_ns | Estimated input slew | ns |
| cap_ff | Estimated load capacitance | fF |
| clock_ns | Target clock period | ns |
| voltage | Supply | V |
| temp_c | Junction temperature | °C |
| via_count | Estimated via count | integer |
| cross_macro | Whether path crosses macro region | 0/1 |
| corner | Nominal speed corner | FF=-1, TT=0, SS=1 |

`design_id` is a grouping identifier, not a training feature. `slack_ns` and `violation` are targets only.

### Experimental protocol

- 144 synthetic design IDs, 160 paths per design, fixed data seed.
- Design groups are disjoint across training, validation and testing; split manifest ships with the repo.
- Prevalence-only dummy classifier, standardized logistic regression, and shallow gradient boosting are benchmarked.
- Choose the highest validation average precision (AP; a summary of the PR curve). Choose classification thresholds on validation using F2, which weights recall more than precision.
- Evaluate all candidates on the untouched test groups once. Do not use the test results to tune the shipped model.
- Train a separate gradient-boosted slack regressor and compare against a constant train-mean baseline.
- Inspect precision, recall, F2, AUROC, AP, confusion matrix, Brier score, empirical reliability bins and slack MAE/RMSE/R². High recall does not imply high precision.
- Export model parameters as plain JSON, no executable pickles. Inference code validates schema and uses the same tree traversal and/or linear scoring as training. Export parity is tested on 100 held-out paths in training.
- Browser what-if analysis is a one-variable sensitivity exercise, not a causal intervention or a constrained optimization.

## Repository map

```
SiliconSight.html             # fully self-contained offline demo
dashboard.template.html      # editable HTML/CSS/JS source
src/generate.py              # reproducible synthetic generator
src/schema.py                # feature contract
src/train.py                 # training and group-wise validation
src/inference.py             # portable standard-library model scorer
src/batch.py                 # sorted CSV path risk output
src/api.py                   # optional REST service
src/build_dashboard.py       # bundle model into the HTML
artifacts/model.json         # model parameters, metrics, sample examples
artifacts/metrics.json       # evaluation results
artifacts/split_manifest.json # frozen group assignments
data/synthetic_paths.csv.gz  # full generated data
data/example_input.csv       # demo batch input
tests/                      # Python and optional Node.js checks
INTERVIEW.md                # walkthrough and interview questions
MODEL_CARD.md               # evaluation summary and scope
```

For the optional portable UI checks, run `node tests/browser_parity.mjs` and `node tests/ui_smoke.mjs`. See `VALIDATION.md` for the actual checks performed and remaining browser verification.

## Limitations and engineering roadmap

A surrogate-generated dataset tests whether the learning pipeline can recover a known nonlinear/noisy relationship. It does **not** establish generalization to real chips. Design identities are synthetic, the features idealized, and the distributions simplified. Logistic regression may win on data dominated by near-linear trends; complexity should earn its place on validation.

To move toward real evidence: collect path features consistently at a specific stage using an authorized open PDK and OpenLane/OpenSTA, match path identities to post-route setup slack, partition by design family and process, benchmark against simple engineering estimates, check uncertainty and calibration under domain shift, and validate high-risk candidates in STA. PDK-specific timing, routing constraints, and real clock networks must be respected. Hold timing is outside scope.
