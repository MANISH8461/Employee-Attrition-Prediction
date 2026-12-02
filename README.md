**Live Demo:** [Open the app](https://employee-attrition-prediction-l6fn.onrender.com/ui)

# Employee Attrition Risk

Score the risk that an employee leaves the company from 26 HR record fields. A scikit-learn logistic regression pipeline is served by a FastAPI backend, with a single-page web form and risk bar on top.

> This is a statistical risk score, not a decision about an individual employee. See [Limitations](#limitations).

![Attrition risk app](docs/screenshot.png)

## Summary

Logistic Regression (`class_weight='balanced'`, threshold 0.675) is the final model. On the held-out test set it catches 22 of 47 leavers (recall 0.47, precision 0.49). A RandomForest and extra features did not help. The main limit is the small number of positive examples (about 190 in training), not the model.

## What it does

- Takes 26 inputs (personal background, role and pay, work history, survey ratings).
- Returns `attrition_risk` (Yes or No), a `risk_score` between 0 and 1, and the `threshold_used`.
- Shows the result on a risk bar at `/ui`, with interactive API docs at `/docs`.
- The decision threshold can be changed per request.

## Data and setup

- Dataset: IBM HR Analytics Employee Attrition & Performance, a fictional dataset
created by IBM data scientists, downloaded from Kaggle:
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

- The CSV is not included in this repository. Download it from the link above and 
place it in `data/` as `HR-Employee-Attrition.csv` to run the `employee_attrition.ipynb`.
- Split: 80/20, stratified, `random_state=42`. Test set: 294 rows, 47 leavers.
- All model, feature and threshold decisions were made on the training set with cross-validation.

## Model results

### Baseline

5-fold CV on the training set, threshold 0.5, original feature set (including rate columns).

| Model | Accuracy | Precision | Recall | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (always "No") | 0.838 | 0.00 | 0.00 | 0.162 | 0.50 |
| Logistic Regression, default | 0.892 | 0.804 | 0.437 | 0.656 | 0.842 |
| Logistic Regression, `class_weight='balanced'` | 0.760 | 0.377 | 0.732 | 0.627 | 0.833 |

- The dummy model reaches 0.838 accuracy, so accuracy alone is not used to judge models. PR-AUC (random baseline 0.162) and recall are used instead.
- Default LR is precise but misses more than half of the leavers.
- Balanced LR catches more leavers at the cost of more false alarms. PR-AUC is unchanged within noise, so `class_weight` moves the operating point; it does not make the model better at ranking.

### Experiment 1: feature sets

Logistic Regression, `class_weight='balanced'`, 5x5 repeated stratified CV on the training set, metric PR-AUC.

| Config | Rate columns | MonthlyIncome | PR-AUC |
|---|---|---|---|
| A: with rates | yes | no | 0.620 ± 0.055 |
| A: no rates | no | no | 0.630 ± 0.054 |
| B: rates + MonthlyIncome | yes | yes | 0.626 ± 0.050 |
| B: no rates + MonthlyIncome | no | yes | 0.634 ± 0.048 |

Rate columns are `MonthlyRate`, `DailyRate`, `HourlyRate`. Effect of adding MonthlyIncome (paired difference): +0.004 ± 0.015.

**Decision:** the differences are within the fold-to-fold noise. For simplicity the rate columns were removed and MonthlyIncome was not added (`JobLevel` is kept).

### Experiment 2: model comparison

**Decision rule (written before running RandomForest):** RandomForest replaces Logistic Regression only if its PR-AUC is better by at least 0.05 and the paired difference is larger than its own std. Otherwise Logistic Regression stays, because it is simpler and easier to explain.

RandomForest used fixed, untuned settings (`n_estimators=300`, `min_samples_leaf=5`, `class_weight='balanced'`) on the same features as LR.

| Model | PR-AUC (5x5 repeated CV) |
|---|---|
| Logistic Regression | 0.630 ± 0.054 |
| RandomForest | 0.554 ± 0.050 |

Paired difference (RF minus LR): -0.076 ± 0.053. RF is worse, and the difference is larger than the noise.

Overfitting check (single 5-fold CV, so numbers differ slightly from the table above):

| Model | Train | CV | Gap |
|---|---|---|---|
| Logistic Regression | 0.70 | 0.635 | 0.07 |
| RandomForest | 0.95 | 0.569 | 0.38 |

RF memorises the training data and does not generalise. LR has a small gap.

**Decision:** Logistic Regression is kept. Extra model flexibility did not help; with about 190 positive training examples the limit is the data, not the model.

### Final model on the test set

- Threshold 0.675, chosen to maximise F1 on out-of-fold training predictions.
- Test results: recall 0.47, precision 0.49, ROC-AUC 0.797, PR-AUC 0.546.
- Confusion matrix (rows = actual No/Yes, columns = predicted No/Yes): `[[224, 23], [25, 22]]`.
- The test PR-AUC is lower than CV (about 0.63) but within one fold-std (0.05), which is normal with 47 positives. The recall of 0.47 has a 95% interval of roughly 0.33 to 0.61.
- The final configuration was evaluated on the test set once, after all decisions were made with cross-validation. Earlier exploratory runs of the first logistic regression were also scored on the test set; no decision was based on them.

## Failure analysis

Based on the test set (47 leavers); 25 were missed.

- Caught leavers (22): 86% do overtime, younger (average age 32), lower satisfaction.
- Missed leavers (25): 44% do overtime, older (average age 38), higher job level, more stock options, higher satisfaction. They look like stayers to the model and get a low score.
- These are averages over 22 and 25 people: a hint, not proof.
- Strongest signals (logistic regression coefficients): overtime, frequent business travel, Sales Representative and Laboratory Technician roles, single marital status and many previous employers push the score towards "will leave". Research Director role, no business travel, no overtime and more total working years push it towards "will stay". No strong coefficient has an implausible sign.
- Coefficients of very small categories (for example Human Resources) rest on few employees and are not interpreted.

## Project structure

```
Employee Attrition/
  app.py                          FastAPI app (API, validation, serves the UI)
  index.html                      Web form and risk bar
  attrition_pipeline_v2.pkl       Pipeline and default threshold ({'pipeline', 'threshold'})
  requirements.txt                Python dependencies
  README.md
  employee_attrition.ipynb                  EDA, experiments and training 
```

## Setup (Windows)

Requires Python 3.12.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```
python -m uvicorn app:app --reload
```

Then open:

- http://127.0.0.1:8000/ui for the web form
- http://127.0.0.1:8000/docs for the interactive API docs

## API

`POST /predict` takes the 26 fields as JSON and returns:

```json
{
  "attrition_risk": "No",
  "risk_score": 0.4,
  "threshold_used": 0.675,
  "note": "Statistical risk score, not a decision about an individual employee."
}
```

Optional query parameter `threshold` (0 to 1) overrides the default of 0.675. Save this as `sample.json`:

```json
{
  "NumCompaniesWorked": 1, "TotalWorkingYears": 1, "YearsSinceLastPromotion": 0,
  "YearsWithCurrManager": 0, "DistanceFromHome": 13, "PercentSalaryHike": 13,
  "YearsAtCompany": 1, "YearsInCurrentRole": 0, "Age": 24, "Education": 2,
  "EnvironmentSatisfaction": 4, "RelationshipSatisfaction": 3,
  "TrainingTimesLastYear": 2, "WorkLifeBalance": 3, "JobInvolvement": 3,
  "JobSatisfaction": 2, "JobLevel": 1, "PerformanceRating": 3, "StockOptionLevel": 1,
  "BusinessTravel": "Non-Travel", "Department": "Sales",
  "EducationField": "Life Sciences", "Gender": "Female",
  "JobRole": "Sales Representative", "MaritalStatus": "Married", "OverTime": "No"
}
```

Then call it:

```
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @sample.json
curl.exe -X POST "http://127.0.0.1:8000/predict?threshold=0.3" -H "Content-Type: application/json" -d @sample.json
```

The first call returns "No" and the second "Yes", with the same `risk_score` of 0.4. This is also how the API was checked against the `employee_attrition.ipynb`: the same record gives the same score (0.3997) in both.

Inputs are validated with Pydantic. Values outside the allowed ranges or lists return a 422 error that names the field. The ranges and categories are defined in `EmployeeData` in `app.py`.

## How the model was built

1. **Preprocessing** (`ColumnTransformer`): 8 skewed numeric columns (`NumCompaniesWorked`, `TotalWorkingYears`, `YearsSinceLastPromotion`, `YearsWithCurrManager`, `DistanceFromHome`, `PercentSalaryHike`, `YearsAtCompany`, `YearsInCurrentRole`) get a Yeo-Johnson `PowerTransformer`; 11 other numeric columns get `StandardScaler`; 7 categorical columns (`BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, `OverTime`) get one-hot encoding.
2. **Model**: `LogisticRegression(class_weight='balanced', max_iter=1000)` in a single `Pipeline`, so the API sends raw column values and the pipeline does the rest.
3. **Threshold**: 0.675, saved in the pickle together with the pipeline.
4. **Columns left out on purpose**: `MonthlyRate`, `DailyRate`, `HourlyRate` (no gain in Experiment 1) and `MonthlyIncome` (no gain, correlated with `JobLevel`).

## Limitations

- The dataset is a well-known fictional HR dataset (IBM), not real company data. The model was not validated on a real organisation.
- Only about 190 positive examples in the training set, so scores vary a lot between folds (std around 0.05).
- `risk_score` is not a calibrated probability: `class_weight='balanced'` shifts it, and calibration was not checked.
- The threshold maximises F1, not a business cost. The right threshold depends on the cost of a false alarm versus a missed leaver.
- The model uses `Gender`, `Age` and `MaritalStatus`, and `MaritalStatus` is among its strongest signals. Using such attributes for decisions about individual employees is a fairness and legal risk. This model must not be used for that.
- The `.pkl` file only loads reliably with the scikit-learn version it was saved with (`<version>`; check with `pip show scikit-learn`).
- `allow_origins=["*"]` in `app.py` is fine for local use. Restrict it before deploying publicly.

## Next steps

- Check calibration and choose the threshold from an estimated cost of false alarms and missed leavers.
- Rerun the CV experiment without `Gender` and `MaritalStatus` and apply the same noise rule.

## Tech stack

Python 3.12, pandas, scikit-learn, FastAPI, Pydantic v2, Uvicorn, vanilla HTML/CSS/JavaScript.

## Author

Manish Bandra.

## License

MIT. See [LICENSE](LICENSE).