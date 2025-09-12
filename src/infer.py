import argparse
import joblib
import pandas as pd
from pathlib import Path

def main(args):
    bundle = joblib.load(args.model)
    pipe = bundle["model"]
    threshold = bundle["threshold"]
    train_cols = bundle["feature_columns"]

    df = pd.read_csv(args.data)

    # Align incoming columns to the training schema
    for c in train_cols:
        if c not in df.columns:
            df[c] = None
    df = df[train_cols]

    proba = pipe.predict_proba(df)[:, 1]
    pred = (proba >= threshold).astype(int)

    out = df.copy()
    out["fraud_proba"] = proba
    out["fraud_pred"] = pred

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Saved predictions → {Path(args.out).resolve()}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="models/model.joblib")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--out", type=str, default="predictions.csv")
    args = p.parse_args()
    main(args)