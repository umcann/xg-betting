import argparse
import yaml
import pandas as pd
from pathlib import Path
import math

def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def expected_score(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

def update_elo(r_a, r_b, score_a, score_b, k=20):
    exp_a = expected_score(r_a, r_b)
    exp_b = expected_score(r_b, r_a)
    new_r_a = r_a + k * (score_a - exp_a)
    new_r_b = r_b + k * (score_b - exp_b)
    return new_r_a, new_r_b

def build_elo_features(df, k=20, init_rating=1500):
    ratings = {}
    elo_home = []
    elo_away = []

    for _, row in df.iterrows():
        home, away = row["HomeTeam"], row["AwayTeam"]
        # mevcut rating yoksa başlat
        r_home = ratings.get(home, init_rating)
        r_away = ratings.get(away, init_rating)

        elo_home.append(r_home)
        elo_away.append(r_away)

        # Maç sonucu
        if row["FTR"] == "H":
            score_h, score_a = 1, 0
        elif row["FTR"] == "A":
            score_h, score_a = 0, 1
        else:
            score_h, score_a = 0.5, 0.5

        new_r_home, new_r_away = update_elo(r_home, r_away, score_h, score_a, k)
        ratings[home] = new_r_home
        ratings[away] = new_r_away

    df["ELO_H"] = elo_home
    df["ELO_A"] = elo_away
    return df

def main(config_path: str):
    cfg = load_config(config_path)
    processed_dir = Path(cfg["data"]["processed_dir"])
    df = pd.read_parquet(processed_dir / "train.parquet")

    # Tarihe göre sırala
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)

    # ELO feature üret
    df = build_elo_features(df, k=20, init_rating=1500)

    out_path = processed_dir / "train_with_elo.parquet"
    df.to_parquet(out_path, index=False)
    print(f"✓ Saved with ELO features: {out_path} (rows={len(df)})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yml")
    args = parser.parse_args()
    main(args.config)
