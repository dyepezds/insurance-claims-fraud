import argparse
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    classification_report, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier

# ⬇️ key: use imblearn Pipeline so SMOTE runs AFTER preprocessing (numeric only)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


def engineer_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Create numeric features from dates and drop raw date columns."""
    df = df.copy()
    # Parse dates safely
    dt_cols = ["TXN_DATE_TIME", "POLICY_EFF_DT", "LOSS_DT", "REPORT_DT"]
    for c in dt_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    # Derived features if available
    if {"LOSS_DT", "POLICY_EFF_DT"}.issubset(df.columns):
        df["policy_age_days"] = (df["LOSS_DT"] - df["POLICY_EFF_DT"]).dt.days
    if {"REPORT_DT", "LOSS_DT"}.issubset(df.columns):
        df["report_delay_days"] = (df["REPORT_DT"] - df["LOSS_DT"]).dt.days
    if "LOSS_DT" in df.columns:
        df["loss_month"] = df["LOSS_DT"].dt.month
        df["loss_dow"] = df["LOSS_DT"].dt.dayofweek

    # Drop raw date columns
    for c in dt_cols:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)

    # Fill any new NaNs from date math
    for c in ["policy_age_days", "report_delay_days", "loss_month", "loss_dow"]:
        if c in df.columns:
            df[c] = df[c].fillna(-1)

    return df


def drop_id_like(df: pd.DataFrame) -> pd.DataFrame:
    """Drop obvious identifier/high-cardinality columns that won't generalize."""
    id_cols = [
        "TRANSACTION_ID", "CUSTOMER_ID", "POLICY_NUMBER", "CUSTOMER_NAME",
        "ADDRESS_LINE1", "ADDRESS_LINE2", "CITY", "STATE", "POSTAL_CODE",
        "SSN", "ROUTING_NUMBER", "ACCT_NUMBER", "AGENT_ID", "VENDOR_ID"
    ]
    keep = [c for c in df.columns if c not in id_cols]
    return df[keep]


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
# ...
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    cat_pipe = ImbPipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),  # use sparse=False if your sklearn complains
    ])

    num_pipe = ImbPipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    preproc = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, categorical),
            ("num", num_pipe, numeric),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preproc


def main(args):
    data_path = Path(args.data)
    model_path = Path(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    if args.target not in df.columns:
        raise ValueError(f"Target '{args.target}' not in data: {df.columns.tolist()}")

    # Map common Y/N style labels to 0/1
    y_raw = df[args.target]
    if y_raw.dtype == object:
        y = (
            y_raw.astype(str).str.strip().str.lower()
            .map({"y": 1, "yes": 1, "true": 1, "1": 1, "n": 0, "no": 0, "false": 0, "0": 0})
        )
    else:
        y = y_raw
    y = y.astype(int)

    # Feature engineering
    X = df.drop(columns=[args.target])
    X = engineer_dates(X)
    X = drop_id_like(X)

    preproc = build_preprocessor(X)

    clf = RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    steps = [
        ("prep", preproc),
        ("smote", SMOTE(random_state=42)) if args.use_smote else ("noop", "passthrough"),
        ("clf", clf),
    ]

    # IMPORTANT: SMOTE inside pipeline AFTER preprocessing
    steps = [("prep", preproc)]
    if args.use_smote:
        steps.append(("smote", SMOTE(random_state=42)))
    steps.append(("clf", clf))
    pipe = ImbPipeline(steps=steps)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, proba)
    prauc = average_precision_score(y_test, proba)
    print(f"ROC-AUC: {roc:.4f} | PR-AUC: {prauc:.4f}")

    # Tune threshold by maximizing F1 on PR curve
    precisions, recalls, thresholds = precision_recall_curve(y_test, proba)
    f1 = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = np.nanargmax(f1)
    best_threshold = thresholds[max(0, best_idx - 1)]
    tuned_preds = (proba >= best_threshold).astype(int)

    print(f"Best threshold (F1): {best_threshold:.3f}")
    print("\nClassification report @ tuned threshold:")
    print(classification_report(y_test, tuned_preds, digits=3))
    print("Confusion matrix @ tuned threshold:")
    print(confusion_matrix(y_test, tuned_preds))

    bundle = {
        "model": pipe,
        "threshold": float(best_threshold),
        "feature_columns": X.columns.tolist(),  # original columns BEFORE prep
        "target": args.target,
    }
    joblib.dump(bundle, model_path)
    print(f"\nSaved model bundle → {model_path.resolve()}")


if __name__ == "__main__":
    import argparse as _argparse
    p = _argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--target", type=str, default="fraud_reported")
    p.add_argument("--model_out", type=str, default="models/model.joblib")
    p.add_argument("--use_smote", action="store_true")
    p.add_argument("--test_size", type=float, default=0.2)
    args = p.parse_args()
    main(args)