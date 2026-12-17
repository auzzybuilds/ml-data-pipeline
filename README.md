# ML Data Pipeline — Income Prediction on UCI Adult

End-to-end tabular ML project: download a real public dataset, clean and featurize it, train and compare two candidate models, evaluate the winner on the official test split, and serve predictions from a FastAPI service. Task: predict whether annual income is `>50K` or `<=50K` from census attributes.

## Results from the real run

Run on 2026-12-17 with Python 3.12.3, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.10.0. All numbers come from `reports/metrics.json`, written by `python -m src.train`.

| Dataset item | Value |
| --- | --- |
| Dataset | UCI Adult (Census Income), Becker & Kohavi (1996), <https://archive.ics.uci.edu/dataset/2/adult> |
| Official train / test rows | 32,561 / 16,281 |
| Features used | 12 (5 numeric, 7 categorical) |
| Positive class (`>50K`) rate | 24.08% train, 23.62% test |
| Dropped columns | `fnlwgt` (census sampling weight), `education` (duplicate of `education_num`) |
| Missing values in train | `workclass` 1,836; `occupation` 1,843; `native_country` 583 |
| Missing values in test | `workclass` 963; `occupation` 966; `native_country` 274 |

Download checksums verified before training: `adult.data` `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`, `adult.test` `a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05`.

### Validation comparison

Official train was split 80/20 into inner train (26,048 rows) and validation (6,513 rows), stratified by target with seed 42. Both models used the same preprocessing and threshold `0.5`.

| Metric | Logistic regression | Histogram gradient boosting |
| --- | ---: | ---: |
| Accuracy | 0.8551 | **0.8766** |
| Precision | 0.7382 | **0.7801** |
| Recall | 0.6167 | **0.6786** |
| F1 | 0.6720 | **0.7258** |
| ROC AUC | 0.9076 | **0.9304** |
| Average precision | 0.7731 | **0.8354** |
| Fit time | 0.408 s | 1.150 s |

Selection used **validation ROC AUC only**. Histogram gradient boosting won, was refit on all 32,561 training rows, and was evaluated once on the official test set.

### Final test results (histogram gradient boosting)

| Metric | Value |
| --- | ---: |
| Accuracy | 0.8710 |
| Precision | 0.7686 |
| Recall | 0.6495 |
| F1 | 0.7041 |
| ROC AUC | 0.9268 |
| Average precision | 0.8243 |
| Predicted positive rate | 0.1996 |
| True negatives / false positives | 11,683 / 752 |
| False negatives / true positives | 1,348 / 2,498 |

Timings: load and clean 0.116 s, validation fits 0.408 s and 1.150 s, final fit 1.081 s, test evaluation 0.115 s, total 3.007 s. Model artifact: 690,438 bytes.

### Live API smoke test

Started with `uvicorn src.api:app` and called with `curl`:

```text
GET /health -> {"status":"ok","model_loaded":true,"model_name":"hist_gradient_boosting","threshold":0.5}
POST /predict (age 45, education_num 13, married, exec-managerial, 50 h/week, capital_gain 15000)
  -> {"prediction":">50K","probability_over_50k":0.9987,"threshold":0.5,"model_name":"hist_gradient_boosting"}
POST /predict (age 23, education_num 9, never-married, adm-clerical, 25 h/week, capital_gain 0)
  -> {"prediction":"<=50K","probability_over_50k":0.0019,"threshold":0.5,"model_name":"hist_gradient_boosting"}
POST /predict (age 5) -> HTTP 422
```

Those two profiles are hand-written API examples, not dataset rows. The test suite also checks the API through FastAPI's test client.

## Architecture

```mermaid
flowchart LR
    U["UCI Adult"] --> D["download_data.py<br/>SHA-256 check"]
    D --> C["features.py<br/>clean, impute, encode, scale"]
    C --> S["Stratified 80/20 split"]
    S --> LR["Logistic regression"]
    S --> HGB["Histogram gradient boosting"]
    LR --> V["Validation metrics<br/>select by ROC AUC"]
    HGB --> V
    V --> R["Refit winner on all train rows"]
    R --> T["Evaluate once on test"]
    T --> M["artifacts/model.joblib"]
    T --> J["reports/metrics.json"]
    M --> API["FastAPI: /health /model-info /predict"]
```

## How it works

**1. Download and checksums.** `scripts/download_data.py` downloads `adult.data` and `adult.test` from UCI into `data/raw/`. It writes a `.part` file, verifies SHA-256, then replaces the destination. Cached files are verified again instead of downloaded. Data is not committed. The test file starts with `|1x3 Cross validator` and labels end with a period (`<=50K.`); `load_adult_csv(..., is_test=True)` skips the header and `clean_adult_frame` strips the period.

**2. Cleaning and features.** `src/features.py` strips values, turns `?` and empty strings into missing values, and maps `<=50K` → `0`, `>50K` → `1` (any other label raises). `fnlwgt` is dropped because it is a census sampling weight, not a personal attribute; keeping it would learn survey design artifacts. `education` is dropped because it duplicates the ordinal `education_num`. Numeric features (5): `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`. Categorical features (7): `workclass`, `marital_status`, `occupation`, `relationship`, `race`, `sex`, `native_country`.

Preprocessing is a `ColumnTransformer`: numeric columns get median imputation then `StandardScaler`; categorical columns get most-frequent imputation then `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`. It is fitted inside each model's `Pipeline`, so imputation values, scaling statistics, and category vocabularies come only from the training fold — no leakage from validation or test rows. Unseen categories at prediction time become all-zero one-hot columns instead of errors.

**3. Candidate models.** Logistic regression (`max_iter=2000`) is the baseline: fast, linear in the one-hot feature space, easy to explain, and a reference for whether a non-linear model is worth the extra complexity. Histogram gradient boosting (`max_iter=300`, `learning_rate=0.06`, `max_leaf_nodes=31`, `l2_regularization=1.0`, early stopping on a 10% internal validation split, patience 20 rounds) can learn interactions such as marital status × education × capital gains. It is strong on medium tabular data and trains in about a second here. Both use threshold `0.5`. No hyperparameter search was run; these are reasonable fixed settings, not tuned results.

**4. Validation and test protocol.** Split official train into 80% inner train and 20% validation (stratified, seed 42); fit both candidates on inner train; select by validation ROC AUC; refit only the winner on all official training rows; evaluate once on the official test set and write `reports/metrics.json`. The test set stays independent of model selection. Validation and test ROC AUC are close (0.9304 vs 0.9268), a useful sign the model did not overfit validation.

**5. Metrics.** Precision = TP / (TP + FP): of people predicted `>50K`, how many actually are. Recall = TP / (TP + FN): of people who actually earn `>50K`, how many the model finds. F1 is their harmonic mean. ROC AUC measures ranking quality across all thresholds and is the selection metric. Average precision summarizes the precision-recall curve, useful because the positive class is only about 24% of the data. At threshold 0.5 the model is conservative: it predicts `>50K` for 19.96% of test rows while the true rate is 23.62%, so recall (0.6495) is lower than precision (0.7686). Lowering the threshold raises recall and lowers precision. The threshold is a product decision stored in the model bundle.

**6. Artifact and API.** `src/train.py` saves a joblib bundle with the fitted pipeline, model name, threshold, feature order, training timestamp, and scikit-learn version. `src/api.py` loads it at startup and exposes `GET /health` (503 if the model is missing), `GET /model-info` (model name, threshold, feature order, test metrics), and `POST /predict` (Pydantic validation, returns label and probability). Request ranges: `age` 17–100, `education_num` 1–16, `hours_per_week` 1–99, non-negative capital values; invalid payloads return 422. If the model file is missing, the API still starts but those endpoints return 503 with a message to run training.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python scripts/download_data.py   # download + verify (not committed)
.venv/bin/python -m src.train               # writes artifacts/model.joblib + reports/metrics.json
.venv/bin/pytest
.venv/bin/uvicorn src.api:app --host 0.0.0.0 --port 8010
```

Example request:

```bash
curl -X POST http://localhost:8010/predict \
  -H "Content-Type: application/json" \
  -d '{"age":45,"workclass":"Private","education_num":13,"marital_status":"Married-civ-spouse","occupation":"Exec-managerial","relationship":"Husband","race":"White","sex":"Male","capital_gain":15000,"capital_loss":0,"hours_per_week":50,"native_country":"United-States"}'
```

Interactive docs: <http://localhost:8010/docs>.

## Tests

Result from this build: **17 passed** (`pytest`, 0.81 s). Coverage: cleaning (whitespace, `?` markers, test-label periods, unknown labels, missing columns), test-file header skipping, preprocessing (finite output, missing numeric values, unseen categories), candidate model construction and metric ranges, selection by ROC AUC, an end-to-end training run on synthetic CSVs including artifact and report writing, API health/info/predict/validation/503 behavior, and download checksum plus cached-file behavior using a local file URL.

## Project structure

```text
ml-data-pipeline/
├── scripts/download_data.py   # Download + SHA-256 verification
├── src/
│   ├── api.py                 # FastAPI prediction service
│   ├── features.py            # Cleaning, schema, preprocessing
│   ├── modeling.py            # Candidate models, metrics, selection
│   └── train.py               # End-to-end training and evaluation
├── tests/                     # pytest suite (17 tests)
├── reports/metrics.json       # Real metrics from the training run
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

`data/` and `artifacts/` are ignored by Git; recreate them with the download and training commands.

## Limits and responsible-use notes

- **Historical data.** Adult comes from a 1994 US Census extract. Feature-income relationships have changed, so the model must not be used to decide anything about people today.
- **Sensitive attributes included.** `sex`, `race`, and `native_country` are features, so the model can reproduce or amplify historical disparities. No fairness audit (equal opportunity, demographic parity by group) was run and no mitigation was applied. A real use would require removing or carefully handling these features and measuring error rates across groups.
- **Not for real decisions.** This demonstrates an end-to-end ML workflow. It must not be used for hiring, lending, benefits, or any high-impact decision.
- **Threshold and calibration.** Metrics use a fixed 0.5 threshold. Probabilities are not calibrated and the threshold was not tuned on validation. A real application would choose a threshold from the relative cost of false positives and false negatives and check calibration.
- **Limited tuning.** Two reasonable configurations were compared; there was no systematic hyperparameter search. The test set was used once for the final model.
- **Data quality.** Missing categorical values are imputed with the most frequent value, which can hide informative missingness. The dataset has some label noise and inconsistent rows.
- **No monitoring.** No drift detection, retraining schedule, or model registry. The API loads one local artifact.

## Verification notes

- All metrics come from the actual training run recorded in `reports/metrics.json`; none were hand-entered or estimated.
- The API was checked with the pytest suite and with a live `uvicorn` process called by `curl`.
- The API is not deployed to a public host; it runs locally. The dataset and model artifact are not committed.
