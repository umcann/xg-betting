# scripts/make_features.py

import argparse
import yaml
import pandas as pd
from pathlib import Path

def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_features(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Minimal feature engineering with rolling stats (leakage-safe)."""

    # Tarih
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)

    # Skorları numeric yap
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")

    # Basit sonuç: HomeWin=1, Draw=0, AwayWin=-1
    df["Result"] = df["FTR"].map({"H": 1, "D": 0, "A": -1})

    # Ev / Deplasman için rolling gol ortalamaları
    features = []
    for team_col, gf_col, ga_col in [
        ("HomeTeam", "FTHG", "FTAG"),
        ("AwayTeam", "FTAG", "FTHG"),
    ]:
        team_stats = (
            df[[team_col, "Date", gf_col, ga_col]]
            .rename(columns={team_col: "Team", gf_col: "GF", ga_col: "GA"})
        )

        team_stats = team_stats.sort_values("Date")
        team_stats["GF_roll"] = (
            team_stats.groupby("Team")["GF"].transform(lambda x: x.shift().rolling(lookback, min_periods=1).mean())
        )
        team_stats["GA_roll"] = (
            team_stats.groupby("Team")["GA"].transform(lambda x: x.shift().rolling(lookback, min_periods=1).mean())
        )

        # Kolonları geri merge et
        df = df.merge(
            team_stats[["Date", "Team", "GF_roll", "GA_roll"]],
            left_on=[team_col, "Date"],
            right_on=["Team", "Date"],
            how="left",
            suffixes=("", f"_{'H' if team_col=='HomeTeam' else 'A'}"),
        )
        df.drop(columns=["Team"], inplace=True)

    return df

def main(config_path: str):
    cfg = load_config(config_path)
    raw_dir = Path(cfg["data"]["raw_dir"])
    processed_dir = Path(cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_dfs = []
    for season in cfg["data"]["seasons"]:
        for league in cfg["data"]["leagues"]:
            raw_file = raw_dir / f"{league}_{season}.csv"
            if not raw_file.exists():
                print(f"× Missing raw file: {raw_file}")
                continue
            df = pd.read_csv(raw_file, encoding="latin1")
            df = build_features(df, lookback=cfg["features"]["lookback_matches"])
            all_dfs.append(df)

    if not all_dfs:
        print("No data processed.")
        return

    final_df = pd.concat(all_dfs, ignore_index=True)
    out_path = processed_dir / "train.parquet"
    final_df.to_parquet(out_path, index=False)
    print(f"✓ Saved processed dataset: {out_path} (rows={len(final_df)})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yml")
    args = parser.parse_args()
    main(args.config)
