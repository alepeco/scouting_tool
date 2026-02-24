# import_excel_to_db.py

import argparse
import sqlite3
from datetime import date
import pandas as pd


DB_PATH = "scouting.db"


def infer_minutes_column(cols):
    candidates = ["Minutes played", "Minutes", "Min"]
    for c in candidates:
        if c in cols:
            return c
    raise ValueError("Could not find a minutes column in Excel.")


def load_and_normalize_excel(xlsx_path: str, league: str, snapshot_date: str) -> pd.DataFrame:
    df_raw = pd.read_excel(xlsx_path)

    # Clean headers
    df_raw.columns = (
        df_raw.columns
        .map(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    cols = df_raw.columns.tolist()

    minutes_col = infer_minutes_column(cols)

    rename_map = {}
    if "Player" in cols:
        rename_map["Player"] = "player_name"
    if "Position" in cols:
        rename_map["Position"] = "positions"
    if minutes_col in cols:
        rename_map[minutes_col] = "minutes"
    if "Team" in cols:
        rename_map["Team"] = "team"
    if "Age" in cols:
        rename_map["Age"] = "age"

    df = df_raw.rename(columns=rename_map).copy()

    # Required columns
    required = ["player_name", "positions", "minutes"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after rename: {missing}")

    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)

    df["league"] = league
    df["snapshot_date"] = snapshot_date

    return df


def upsert_league_snapshot(df: pd.DataFrame, db_path: str = DB_PATH):
    league = df["league"].iloc[0]
    snapshot_date = df["snapshot_date"].iloc[0]

    con = sqlite3.connect(db_path)
    try:
        # 0) Sicherstellen, dass die Tabelle existiert
        cur = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='player_stats'"
        )
        exists = cur.fetchone() is not None

        if not exists:
            # Leeren Frame mit derselben Spaltenstruktur schreiben → erzeugt Tabelle
            df.head(0).to_sql("player_stats", con, if_exists="replace", index=False)

        # 1) Alte Daten für diese Liga + Snapshot löschen (falls vorhanden)
        con.execute(
            "DELETE FROM player_stats WHERE league = ? AND snapshot_date = ?",
            (league, snapshot_date),
        )
        con.commit()

        # 2) Neue Daten anhängen
        df.to_sql("player_stats", con, if_exists="append", index=False)

        # 3) Indexe für Performance (nur einmalig angelegt)
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_player_stats_league_snapshot "
            "ON player_stats(league, snapshot_date)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_player_stats_player "
            "ON player_stats(player_name)"
        )
        con.commit()
    finally:
        con.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("excel_path", help="Path to Wyscout Excel export")
    parser.add_argument("--league", required=True, help='League name, e.g. "Promotion League"')
    parser.add_argument(
        "--snapshot_date",
        default=date.today().isoformat(),
        help='Snapshot date in YYYY-MM-DD format (default: today)',
    )
    args = parser.parse_args()

    df = load_and_normalize_excel(args.excel_path, args.league, args.snapshot_date)
    upsert_league_snapshot(df)

    print(f"Imported {len(df)} rows for league={args.league}, snapshot_date={args.snapshot_date} into {DB_PATH}")


if __name__ == "__main__":
    main()