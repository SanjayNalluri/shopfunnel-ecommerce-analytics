"""ShopFunnel | extract.py
Runs the SQL in the sql/ folder on BigQuery and saves the result to data/sessions.csv.

Usage (from the ShopFunnel folder):
    python extract.py YOUR_GOOGLE_CLOUD_PROJECT_ID

The first run opens a browser window to sign in with your Google account.
"""
import sys
from pathlib import Path

import pandas_gbq

ROOT = Path(__file__).parent


def main():
    if len(sys.argv) < 2:
        print("Usage: python extract.py YOUR_GOOGLE_CLOUD_PROJECT_ID")
        sys.exit(1)
    project_id = sys.argv[1]

    sql = (ROOT / "sql" / "01_sessions.sql").read_text(encoding="utf-8")
    print("Running 01_sessions.sql on BigQuery (takes about a minute)...")
    df = pandas_gbq.read_gbq(sql, project_id=project_id, dialect="standard", progress_bar_type=None)

    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "sessions.csv", index=False)

    print(f"Saved {len(df):,} sessions from {df['user_pseudo_id'].nunique():,} users")
    print(f"Purchase sessions: {int(df['purchased'].sum()):,}")
    print(f"Revenue (USD): {df['revenue'].sum():,.2f}")
    print(f"Dates: {df['session_date'].min()} to {df['session_date'].max()}")


if __name__ == "__main__":
    main()
