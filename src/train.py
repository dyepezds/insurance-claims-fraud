import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report

# --- 1. Generate a fake dataset (so it runs without external files) ---
np.random.seed(42)
n = 1000
df = pd.DataFrame({
    "claim_amount": np.random.exponential(2000, n),
    "customer_age": np.random.randint(18, 80, n),
    "num_prior_claims": np.random.poisson(1, n),
    "fraud_flag": np.random.binomial(1, 0.1, n)  # 10% fraud
})

# --- 2. Train/test split ---
X = df.drop(columns=["fraud_flag"])
y = df["fraud_flag"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- 3. Train model ---
model = RandomForestClassifier(
    n_estimators=100, class_weight="balanced", random_state=42
)
model.fit(X_train, y_train)

# --- 4. Evaluate ---
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("ROC-AUC:", roc_auc_score(y_test, y_proba))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))