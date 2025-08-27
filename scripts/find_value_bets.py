# scripts/find_value_bets.py

import argparse
import yaml
import pandas as pd
import numpy as np
import math
from pathlib import Path
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.preprocessing import LabelEncoder

def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def poisson_match_probs(model_home, model_away, row, max_goals=10):
    lam_home = model_home.predict(row)[0]
    lam_away = model_away.predict(row)[0]

    probs_home = [math.exp(-lam_home) * lam_home**k / math.factorial(k) for k in range(max_goals+1)]
    probs_away = [math.exp(-lam_away) * lam_away**k / math.factorial(k) for k in range(max_goals+1)]

    p_matrix = np.outer(probs_home, probs_away)

    p_H = np.tril(p_matrix, -1).sum()
    p_D = np.trace(p_matrix)
    p_A = np.triu(p_matrix, 1).sum()

    total = p_H + p_D + p_A
    return p_H/total, p_D/total, p_A/total

def main(config_path: str):
    cfg = load_config(config_path)
    processed_dir = Path(cfg["data"]["processed_dir"])
    df = pd.read_parquet(processed_dir / "train.parquet")

    feature_cols = ["GF_roll", "GA_roll", "GF_roll_A", "GA_roll_A"]
    odds_cols = ["B365H", "B365D", "B365A"]

    df = df.dropna(subset=feature_cols + odds_cols + ["FTR"])
    X = df[feature_cols]

    # Encode target
    le = LabelEncoder()
    y = le.fit_transform(df["FTR"])  # H=0, D=1, A=2

    # ---- Logistic model ----
    logit = LogisticRegression(max_iter=1000, multi_class="multinomial")
    logit.fit(X, y)
    logit_probs = logit.predict_proba(X)
    df["logit_p_H"] = logit_probs[:, le.transform(["H"])[0]]
    df["logit_p_D"] = logit_probs[:, le.transform(["D"])[0]]
    df["logit_p_A"] = logit_probs[:, le.transform(["A"])[0]]

    # ---- Poisson model ----
    model_home = PoissonRegressor(max_iter=1000)
    model_away = PoissonRegressor(max_iter=1000)
    model_home.fit(X, df["FTHG"])
    model_away.fit(X, df["FTAG"])

    poisson_probs = []
    for _, row in X.iterrows():
        p_H, p_D, p_A = poisson_match_probs(model_home, model_away, row.to_frame().T)
        poisson_probs.append([p_H, p_D, p_A])
    poisson_probs = np.array(poisson_probs)

    df["pois_p_H"] = poisson_probs[:, 0]
    df["pois_p_D"] = poisson_probs[:, 1]
    df["pois_p_A"] = poisson_probs[:, 2]

    # ---- Ensemble (average of logit + poisson) ----
    df["ens_p_H"] = (df["logit_p_H"] + df["pois_p_H"]) / 2
    df["ens_p_D"] = (df["logit_p_D"] + df["pois_p_D"]) / 2
    df["ens_p_A"] = (df["logit_p_A"] + df["pois_p_A"]) / 2

    # ---- Normalize bookmaker implied probs ----
    for col, newcol in zip(odds_cols, ["b_H", "b_D", "b_A"]):
        df[newcol] = 1 / df[col]
    df["b_sum"] = df[["b_H", "b_D", "b_A"]].sum(axis=1)
    for col in ["b_H", "b_D", "b_A"]:
        df[col] = df[col] / df["b_sum"]

    bets = []
    for i, row in df.iterrows():
        for outcome in ["H", "D", "A"]:
            odds = row[f"B365{outcome}"]

            # Logit EV
            p_logit = row[f"logit_p_{outcome}"]
            ev_logit = p_logit * odds - 1
            if ev_logit > 0:
                bets.append({
                    "Model": "Logit",
                    "Date": row["Date"],
                    "HomeTeam": row["HomeTeam"],
                    "AwayTeam": row["AwayTeam"],
                    "Outcome": outcome,
                    "ModelProb": p_logit,
                    "Odds": odds,
                    "EV": ev_logit,
                    "Result": row["FTR"]
                })

            # Poisson EV
            p_pois = row[f"pois_p_{outcome}"]
            ev_pois = p_pois * odds - 1
            if ev_pois > 0:
                bets.append({
                    "Model": "Poisson",
                    "Date": row["Date"],
                    "HomeTeam": row["HomeTeam"],
                    "AwayTeam": row["AwayTeam"],
                    "Outcome": outcome,
                    "ModelProb": p_pois,
                    "Odds": odds,
                    "EV": ev_pois,
                    "Result": row["FTR"]
                })

            # Ensemble EV
            p_ens = row[f"ens_p_{outcome}"]
            ev_ens = p_ens * odds - 1
            if ev_ens > 0:
                bets.append({
                    "Model": "Ensemble",
                    "Date": row["Date"],
                    "HomeTeam": row["HomeTeam"],
                    "AwayTeam": row["AwayTeam"],
                    "Outcome": outcome,
                    "ModelProb": p_ens,
                    "Odds": odds,
                    "EV": ev_ens,
                    "Result": row["FTR"]
                })

    out_df = pd.DataFrame(bets)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "value_bets.csv"
    out_df.to_csv(out_path, index=False)

    print(f"✓ Saved value bets to {out_path} (found {len(out_df)} bets)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yml")
    args = parser.parse_args()
    main(args.config)
