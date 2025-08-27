# scripts/train_poisson.py

import argparse
import yaml
import pandas as pd
from pathlib import Path
import numpy as np
import math
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import log_loss

def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def poisson_match_probs(model_home, model_away, row, max_goals=10):
    """
    Simulate match outcome probabilities (H/D/A) using two Poisson regressors.
    Olasılıkları normalize ederek döner (toplam = 1).
    """
    lam_home = model_home.predict(row)[0]
    lam_away = model_away.predict(row)[0]

    probs_home = [math.exp(-lam_home) * lam_home**k / math.factorial(k) for k in range(max_goals+1)]
    probs_away = [math.exp(-lam_away) * lam_away**k / math.factorial(k) for k in range(max_goals+1)]

    p_matrix = np.outer(probs_home, probs_away)

    p_H = np.tril(p_matrix, -1).sum()  # home goals > away goals
    p_D = np.trace(p_matrix)           # draw
    p_A = np.triu(p_matrix, 1).sum()   # away goals > home goals

    # --- normalize ---
    total = p_H + p_D + p_A
    if total > 0:
        p_H, p_D, p_A = p_H / total, p_D / total, p_A / total

    return p_H, p_D, p_A

def main(config_path: str):
    cfg = load_config(config_path)
    processed_dir = Path(cfg["data"]["processed_dir"])
    df = pd.read_parquet(processed_dir / "train.parquet")

    feature_cols = ["GF_roll", "GA_roll", "GF_roll_A", "GA_roll_A"]
    df = df.dropna(subset=feature_cols + ["FTHG", "FTAG", "FTR"])

    X = df[feature_cols]
    y_home = df["FTHG"]
    y_away = df["FTAG"]

    # ---- Train two Poisson regressors ----
    model_home = PoissonRegressor(max_iter=1000)
    model_away = PoissonRegressor(max_iter=1000)

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_home_train, y_home_test = y_home.iloc[:split_idx], y_home.iloc[split_idx:]
    y_away_train, y_away_test = y_away.iloc[:split_idx], y_away.iloc[split_idx:]

    model_home.fit(X_train, y_home_train)
    model_away.fit(X_train, y_away_train)

    # ---- Predict match outcome probabilities ----
    probs = []
    for _, row in X_test.iterrows():
        p_H, p_D, p_A = poisson_match_probs(model_home, model_away, row.to_frame().T)
        probs.append([p_H, p_D, p_A])
    probs = np.array(probs)

    # ---- Evaluate log loss ----
    mapping = {"H": 0, "D": 1, "A": 2}
    y_test = df["FTR"].iloc[split_idx:].map(mapping)
    ll = log_loss(y_test, probs)

    print("Poisson Model Evaluation:")
    print(f"  Log Loss: {ll:.3f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yml")
    args = parser.parse_args()
    main(args.config)
