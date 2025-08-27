# scripts/train_models.py

import argparse
import yaml
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main(config_path: str):
    cfg = load_config(config_path)
    processed_dir = Path(cfg["data"]["processed_dir"])

    # Yeni elo datasetini oku
    df = pd.read_parquet(processed_dir / "train_with_elo.parquet")

    # ---- Feature & Target Seçimi ----
    feature_cols = [
        "GF_roll", "GA_roll", "GF_roll_A", "GA_roll_A",
        "ELO_H", "ELO_A"
    ]
    target_col = "FTR"

    df = df.dropna(subset=feature_cols + [target_col])
    X = df[feature_cols]
    y = df[target_col]

    # Encode target (H=0, D=1, A=2)
    mapping = {"H": 0, "D": 1, "A": 2}
    y_enc = y.map(mapping)

    # ---- Train/Test Split (time-based) ----
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y_enc.iloc[:split_idx], y_enc.iloc[split_idx:]

    # ---- Model ----
    model = LogisticRegression(max_iter=1000, multi_class="multinomial")
    model.fit(X_train, y_train)

    # ---- Predict & Evaluate ----
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    ll = log_loss(y_test, y_prob)

    print(f"Accuracy: {acc:.3f}")
    print(f"Log Loss: {ll:.3f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yml")
    args = parser.parse_args()
    main(args.config)
