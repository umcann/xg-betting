# scripts/backtest.py

import argparse
import pandas as pd
from pathlib import Path

def main():
    in_path = Path("outputs/value_bets.csv")
    if not in_path.exists():
        print("× No value_bets.csv found. Run find_value_bets.py first.")
        return

    df = pd.read_csv(in_path)
    if df.empty:
        print("× No bets in file.")
        return

    models = df["Model"].unique()
    results = {}

    for model in models:
        sub = df[df["Model"] == model]
        bankroll = 100.0
        stake_frac = 0.01  # %1
        bets = 0
        wins = 0

        for _, row in sub.iterrows():
            stake = bankroll * stake_frac
            outcome = row["Outcome"]
            result = row["Result"]

            if outcome == result:
                bankroll += stake * (row["Odds"] - 1)
                wins += 1
            else:
                bankroll -= stake
            bets += 1

        roi = (bankroll - 100) / 100
        results[model] = {
            "Bets": bets,
            "Wins": wins,
            "FinalBankroll": bankroll,
            "ROI": roi
        }

    print("Backtest summary by model:")
    for model, res in results.items():
        print(f"\nModel: {model}")
        print(f"  Bets placed: {res['Bets']}")
        print(f"  Wins: {res['Wins']}")
        print(f"  Final bankroll: {res['FinalBankroll']:.2f}")
        print(f"  ROI: {res['ROI']:.2%}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    main()
