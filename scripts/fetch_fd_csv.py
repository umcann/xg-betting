# scripts/fetch_fd_csv.py

import argparse
import os
import sys
import requests
import pandas as pd
import yaml
import certifi
from pathlib import Path
from io import StringIO
import urllib3

def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def download_csv(url: str) -> str:
    """Download CSV text from url, with SSL fallback."""
    try:
        # İlk deneme: certifi bundle ile
        resp = requests.get(url, timeout=30, verify=certifi.where())
        resp.raise_for_status()
        return resp.text
    except requests.exceptions.SSLError:
        print("⚠ SSL verify failed, retrying with verify=False (insecure)...", file=sys.stderr)
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        resp = requests.get(url, timeout=30, verify=False)
        resp.raise_for_status()
        return resp.text

def read_csv_robust(text: str) -> pd.DataFrame:
    """Try to parse CSV with common delimiters."""
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(StringIO(text), sep=sep, encoding="latin1", engine="python")
            if {"Date", "HomeTeam", "AwayTeam"}.issubset(df.columns):
                return df
        except Exception:
            continue
    raise ValueError("CSV parsing failed with common delimiters")

def main(config_path: str):
    cfg = load_config(config_path)
    raw_dir = Path(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    for season in cfg["data"]["seasons"]:
        for league in cfg["data"]["leagues"]:
            url = cfg["data"]["source"].format(season=season, league=league)
            fname = f"{league}_{season}.csv"
            out_path = raw_dir / fname
            print(f"→ Downloading {url}")

            try:
                text = download_csv(url)
                df = read_csv_robust(text)
                df.to_csv(out_path, index=False)
                print(f"✓ Saved {out_path} (rows={len(df)})")
            except Exception as e:
                print(f"× Failed {league}-{season}: {e}", file=sys.stderr)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yml")
    args = parser.parse_args()
    main(args.config)
