![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Last Commit](https://img.shields.io/github/last-commit/dyepezds/insurance-claims-fraud?color=yellow)
![Repo Stars](https://img.shields.io/github/stars/dyepezds/insurance-claims-fraud?style=social)

# 🕵️ Insurance Claims Fraud Detection

This project demonstrates an **end-to-end machine learning workflow** for detecting fraudulent insurance claims.

It combines **supervised learning** (Random Forest, XGBoost) with **class imbalance handling (SMOTE, class weights)** and a demo **Streamlit app** for scoring new claims.

---

## 🚀 Business Context
Insurance fraud costs the U.S. industry an estimated **$308 billion annually**.  
Accurately identifying high-risk claims helps insurers reduce losses while minimizing false alarms that slow down legitimate claims.

This project shows how a Data Scientist can:
- Clean and prepare claims data
- Build a fraud detection pipeline
- Tune thresholds for business cost trade-offs
- Deploy results via an interactive app

---

## 🛠 Tech Stack
- **Python 3.11**
- **scikit-learn, imbalanced-learn, xgboost**
- **pandas, numpy, matplotlib, plotly**
- **Streamlit** (demo UI)
- **joblib** (model persistence)

---

## 📂 Project Structure
insurance-claims-fraud/
├── app/ # Streamlit demo app
├── data/ # raw/processed data (gitignored)
├── models/ # saved model bundles (gitignored)
├── notebooks/ # exploratory analysis, PR/ROC curves, SHAP
├── reports/figures/ # generated plots, demo screenshot
├── src/ # training & inference code
│ ├── train.py
│ └── infer.py
├── requirements.txt
└── README.md

---

## 📊 Results

Trained on the **Mendeley Insurance Claims dataset**, the model achieved:

- **ROC-AUC:** 0.85  
- **PR-AUC:** 0.58  
- **Best decision threshold (F1):** 0.315  
- **Fraud Precision:** 0.61  
- **Fraud Recall:** 0.84  
- **Fraud F1-score:** 0.71  

Confusion Matrix (threshold = 0.315):

|               | Predicted Legit | Predicted Fraud |
|---------------|-----------------|-----------------|
| **Actual Legit** | 125             | 26              |
| **Actual Fraud** | 8               | 41              |

### Evaluation Visuals

**ROC Curve**  
![ROC Curve](reports/figures/roc_curve.png)  
*Shows the model’s ability to distinguish fraud from legitimate claims (AUC = 0.85).*

**Precision–Recall Curve**  
![PR Curve](reports/figures/pr_curve.png)  
*Highlights performance on the imbalanced fraud dataset. Higher area means better fraud detection while minimizing false alarms.*

**SHAP Feature Importance**  
![SHAP Summary](reports/figures/shap_summary.png)  
*Explains which input features most influence fraud predictions, supporting model transparency and trust.*

---

## ⚙️ Quickstart

```bash
# 1. Create environment & install dependencies
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Train
python -m src.train --data data/raw/claims.csv --target fraud_reported --model_out models/model.joblib --use_smote

# 3. Inference
python -m src.infer --model models/model.joblib --data data/raw/claims.csv --out predictions.csv

# 4. Streamlit demo
streamlit run app/streamlit_app.py```
