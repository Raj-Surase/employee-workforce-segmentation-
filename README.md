# Employee Attrition Analytics Platform

**IBM Assignment 5 - Advanced Analytics, Deployment & Enterprise Delivery**
Author: Anshuman Gaikwad (edit as needed)

An end-to-end HR analytics platform that predicts employee attrition, compares Neural Networks with classical ML,
Bayesian and Discriminant-Analysis models, serves the best model through a REST API (locally and on
IBM Watson Machine Learning), and presents everything in an interactive HR dashboard and an executive deck.

> ⚠️ **About the data.** The project was generated without internet access, so `data/hr_attrition.csv` is a
> **synthetic** dataset with the *same schema* as the public IBM HR Analytics Employee Attrition dataset.
> **For your submission, use the real data:** download `WA_Fn-UseC_-HR-Employee-Attrition.csv` from Kaggle
> ("IBM HR Analytics Employee Attrition & Performance"), save it in `data/`, then re-run steps 2-4 below.
> The code detects the real file automatically and every report/deck number regenerates.

## Deliverables checklist (from the assignment)

| Assignment deliverable | Where |
|---|---|
| End-to-end HR analytics platform | `src/` (data, training, KPIs, Bayesian analysis) |
| Advanced analytics: NN vs classical ML, Bayesian, Discriminant Analysis | `src/train.py`, `src/bayes.py` -> `models/model_comparison.csv` |
| Interactive dashboard | `dashboard/app.py` (Streamlit) |
| Deployed prediction model (Watson Studio / WML) | `watson/deploy_to_watson.py` + `docs/WATSON_DEPLOYMENT_GUIDE.md` |
| REST API / scoring endpoint | `api/app.py` (local) and Watson endpoint via `watson/score_watson.py` |
| Automated retraining / deployment (Watson Studio Jobs) | `watson/retrain_job.py` |
| REST API documentation | `docs/API_DOCUMENTATION.md` |
| Final technical report | `docs/TECHNICAL_REPORT.docx` / `.md` |
| Executive presentation | `docs/Executive_Presentation.pptx` |
| Git repository with project history | `scripts/init_git_history.sh` (creates staged commits) |

## Project structure
```
├── api/app.py                 Flask REST API (predict, batch, WML-format score, health)
├── dashboard/app.py           Streamlit HR dashboard
├── src/                       config, data_gen, preprocess, train, bayes, kpis, make_docs
├── watson/                    wml_utils, deploy_to_watson, score_watson, retrain_job
├── tests/test_project.py      unit + API tests
├── docs/                      report, deck, API docs, Watson guide
├── data/                      dataset, sample_request.json, scored_employees.csv
├── models/                    best_model.joblib, metrics.json, comparison + importance CSVs
└── reports/figures/           ROC, confusion matrix, feature importance, model comparison
```

## Setup (VS Code)
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```
Python 3.10+ recommended.

## Run it
```bash
# 1. (optional) put the real Kaggle CSV in data/  - otherwise synthetic data is generated
python -m src.data_gen          # synthetic data only

# 2. Train + compare all models, pick best, save artefacts and figures
python -m src.train

# 3. Bayesian department analysis
python -m src.bayes

# 4. Regenerate technical report + executive deck with the latest numbers
python -m src.make_docs

# 5. Tests
python -m unittest discover -s tests -v

# 6. Dashboard  -> http://localhost:8501
streamlit run dashboard/app.py

# 7. REST API   -> http://127.0.0.1:5000
python -m api.app
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d @data/sample_request.json
```

## Models compared
| Family | Model |
|---|---|
| Classical ML | Logistic Regression, Random Forest, Gradient Boosting |
| Neural network | MLPClassifier (dropout-style regularisation via `alpha` + early stopping) |
| Bayesian | Gaussian Naive Bayes; Beta-Binomial posterior attrition rates per department |
| Discriminant analysis | LDA, QDA (regularised) |

All models share one scikit-learn `Pipeline` (scaler + one-hot encoder + classifier), are tuned with 5-fold
`GridSearchCV` on ROC-AUC, and the winner is chosen on **cross-validated** AUC (the test set is not used for selection).

## IBM Watson deployment
See **`docs/WATSON_DEPLOYMENT_GUIDE.md`**. Short version:
```bash
cp .env.example .env     # fill in WML_URL, WML_API_KEY, WML_SPACE_ID  (never commit .env)
python -m watson.deploy_to_watson     # store model + create online deployment
python -m watson.score_watson         # call the deployed endpoint
```
The Watson scripts require your own IBM Cloud account and **were not executed during generation** - you must run them
once and screenshot the deployment/scoring output for your submission.

## Limitations
Synthetic data unless replaced; snapshot data (no calendar trends); class-weighted probabilities are uncalibrated;
predictions are for prioritising HR conversations, not for automated decisions about people.
