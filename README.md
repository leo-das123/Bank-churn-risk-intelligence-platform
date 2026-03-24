# 🏦 Bank Customer Churn Risk Intelligence Platform

A production-grade applied ML system for predicting bank customer churn, scoring risk, and generating retention recommendations — deployable on Streamlit Cloud.

---

## 📁 Project Structure

```
bank-churn-risk-intelligence-platform/
├── app.py               ← Streamlit dashboard
├── train_model.py       ← ML training pipeline
├── churn_model.pkl      ← Saved model artefact (generated)
├── data.csv             ← Dataset (add your own)
├── requirements.txt     ← Dependencies
├── README.md
├── research_paper.pdf   ← (add your own)
└── executive_summary.pdf← (add your own)
```

---

## ⚙️ Setup & Run (Python 3.10.5 / VS Code)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your dataset as data.csv (10,000 rows banking churn dataset)

# 3. Train the model
python train_model.py

# 4. Launch the dashboard
streamlit run app.py
```

---

## 🗂️ Dataset Format

The `data.csv` file must contain these columns:

| Column | Type | Description |
|---|---|---|
| CreditScore | int | Customer credit score |
| Geography | str | France / Germany / Spain |
| Gender | str | Male / Female |
| Age | int | Customer age |
| Tenure | int | Years with bank |
| Balance | float | Account balance |
| NumOfProducts | int | Products held |
| HasCrCard | int | 0 or 1 |
| IsActiveMember | int | 0 or 1 |
| EstimatedSalary | float | Annual salary estimate |
| Exited | int | 1 = Churned, 0 = Stayed |

Optional columns dropped automatically: `CustomerId`, `Surname`

---

## 🧠 ML Pipeline

- **Preprocessing**: Median imputation + StandardScaler (numerical), OneHotEncoder (categorical) via `ColumnTransformer`
- **Feature Engineering**: `BalanceSalaryRatio`, `AgeTenureRatio`, `ProductPerYear`
- **Baseline Models**: Logistic Regression, Decision Tree, Gradient Boosting
- **Final Model**: Random Forest (GridSearchCV tuned, class-balanced)
- **Threshold**: F1-optimised on validation set
- **Evaluation**: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix

---

## 🖥️ Dashboard Modules

| Module | Description |
|---|---|
| KPI Cards | Risk score, probability, classification, model AUC |
| Risk Gauge | Visual 0–100 score bar with Low/Medium/High zones |
| Population Histogram | Customer position vs stay/churn distribution |
| Feature Importance | Top 10 Random Forest feature drivers |
| Retention Recommendations | Business-language action recommendations |
| Executive Decision Panel | P1/P2/P3 priority with channel and budget |
| Batch Scoring | CSV upload → scored CSV download |
| Model Diagnostics | Hidden expander: confusion matrix + metrics |

---

## ☁️ Streamlit Cloud Deployment

1. Push project folder to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repo, set `app.py` as the entry point
4. Deploy — `requirements.txt` handles all dependencies

> **Note**: `churn_model.pkl` must be committed to the repo (run `train_model.py` locally first and commit the `.pkl` file).

---

## 🛠️ Tech Stack

- **Python** 3.10.5
- **Scikit-learn** — ML pipeline, GridSearchCV, Random Forest
- **Streamlit** — Dashboard UI
- **Pandas / NumPy** — Data processing
- **Matplotlib / Seaborn** — Visualisation
- **Joblib** — Model serialisation
