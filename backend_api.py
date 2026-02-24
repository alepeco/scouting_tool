from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sqlite3
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime

from scouting_core import (
    compute_profile_scores,
    get_radar_payload,
    make_radar_figure,
    THEME,
    percentile_score,
    filter_by_positions,
)

DB_PATH = "scouting.db"

app = FastAPI(title="Scouting Backend API")


# -------------------------------
# DB helpers
# -------------------------------
def get_connection():
    return sqlite3.connect(DB_PATH)


def load_league_snapshot(league: str, snapshot_date: str | None) -> pd.DataFrame:
    con = get_connection()
    try:
        if snapshot_date:
            query = """
                SELECT *
                FROM player_stats
                WHERE league = ?
                  AND snapshot_date = ?
            """
            params = (league, snapshot_date)
        else:
            query = """
                SELECT *
                FROM player_stats
                WHERE league = ?
                  AND snapshot_date = (
                      SELECT MAX(snapshot_date)
                      FROM player_stats
                      WHERE league = ?
                  )
            """
            params = (league, league)

        df = pd.read_sql_query(query, con, params=params)
    finally:
        con.close()

    df.columns = (
        df.columns
        .map(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    if "minutes" in df.columns:
        df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)

    return df


def load_profiles(path: str = "profiles.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def choose_simple_key_metrics(df: pd.DataFrame) -> dict:
    """
    Fallback: automatisch einige numerische Metriken als Key Metrics waehlen.
    Wird genutzt, wenn kein Profil angegeben ist oder das Profil keine Key Metrics hat.
    """
    base_known = {"player_name", "team", "league", "age", "minutes", "positions", "snapshot_date"}
    metric_candidates = []

    for col in df.columns:
        if col in base_known:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().any():
            metric_candidates.append(col)

    key_metrics = {}
    # Nimm z.B. die ersten 8 Kandidaten
    for col in metric_candidates[:8]:
        key_metrics[col] = {"weight": 1.0, "direction": "high"}

    if not key_metrics:
        raise ValueError("No numeric metrics found to build radar on.")

    return key_metrics


# -------------------------------
# Request Models
# -------------------------------
class RadarRequest(BaseModel):
    league: str
    player_name: str
    snapshot_date: str | None = None  # optional -> falls None: neuester Snapshot
    profile_name: str | None = None   # optional -> Profilname aus profiles.json

class PercentileRequest(BaseModel):
    league: str
    snapshot_date: str | None = None
    positions: list[str] | None = None    # z.B. ["AM", "10", "RW"]
    metrics: list[str]                    # z.B. ["xG", "Shots", "Assists"]
    direction_by_metric: dict[str, str] | None = None
    min_minutes: int = 0                  # optionaler Filter

# -------------------------------
# Endpoints
# -------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat() + "Z"}


@app.get("/snapshot/columns")
def snapshot_columns(league: str, snapshot_date: str | None = None):
    """
    Gibt alle Spaltennamen fuer eine Liga + Snapshot zurueck.
    Hilfreich, damit ein Bot weiss, welche Metriken vorhanden sind.
    """
    df = load_league_snapshot(league, snapshot_date)
    if df.empty:
        raise HTTPException(status_code=404, detail="No data for this league/snapshot")
    return {"columns": df.columns.tolist()}


@app.get("/players/search")
def search_players(league: str, q: str, snapshot_date: str | None = None):
    """
    Einfache Suche nach Spielernamen (contains, case-insensitive).
    Gut fuer den Bot, um richtige Schreibweise zu finden.
    """
    df = load_league_snapshot(league, snapshot_date)
    if df.empty:
        raise HTTPException(status_code=404, detail="No data for this league/snapshot")

    if "player_name" not in df.columns:
        raise HTTPException(status_code=500, detail="Column 'player_name' missing in DB")

    mask = df["player_name"].astype(str).str.contains(q, case=False, na=False)
    results = df.loc[mask, ["player_name", "team", "positions", "league", "snapshot_date"]].head(20)

    return {
        "count": int(len(results)),
        "players": results.to_dict(orient="records"),
    }


@app.get("/player")
def get_player(league: str, player_name: str, snapshot_date: str | None = None):
    """
    Liefert alle Spalten fuer einen Spieler (volle Zeile aus der DB).
    Ideal, um z.B. ein Word-Template mit 1-5 Skalen zu fuellen.
    """
    df = load_league_snapshot(league, snapshot_date)
    if df.empty:
        raise HTTPException(status_code=404, detail="No data for this league/snapshot")

    if "player_name" not in df.columns:
        raise HTTPException(status_code=500, detail="Column 'player_name' missing in DB")

    mask_exact = df["player_name"].astype(str).str.lower() == player_name.lower()
    matches = df.loc[mask_exact]

    if matches.empty:
        mask_contains = df["player_name"].astype(str).str.contains(player_name, case=False, na=False)
        matches = df.loc[mask_contains]

    if matches.empty:
        raise HTTPException(status_code=404, detail="Player not found")

    row = matches.iloc[0]
    return {"player": row.to_dict()}

@app.post("/radar")
def create_radar(req: RadarRequest):
    """
    Generiert ein Radar fuer einen Spieler und speichert es als PNG im Ordner 'radars'.
    Nutzt, falls vorhanden, das angegebene Profil aus profiles.json.
    Gibt den lokalen Pfad zurueck (im Cloud-Setup dann URL).
    """
    df = load_league_snapshot(req.league, req.snapshot_date)
    if df.empty:
        raise HTTPException(status_code=404, detail="No data for this league/snapshot")

    if "player_name" not in df.columns:
        raise HTTPException(status_code=500, detail="Column 'player_name' missing in DB")

    # Spieler suchen (exakter match, fallback auf contains)
    mask_exact = df["player_name"].astype(str).str.lower() == req.player_name.lower()
    matches = df.loc[mask_exact]

    if matches.empty:
        mask_contains = df["player_name"].astype(str).str.contains(req.player_name, case=False, na=False)
        matches = df.loc[mask_contains]

    if matches.empty:
        raise HTTPException(status_code=404, detail="Player not found")

    # Falls mehrere Treffer: nimm den ersten
    row = matches.iloc[0]

    # Key Metrics ueber Profil oder Fallback waehlen
    key_metrics: dict
    profiles = {}
    try:
        profiles = load_profiles()
    except FileNotFoundError:
        profiles = {}

    if req.profile_name and profiles and req.profile_name in profiles:
        profile = profiles[req.profile_name]
        profile_key_metrics = profile.get("key_metrics", {})
        # Falls Profil keine Key Metrics hat -> Fallback
        if profile_key_metrics:
            key_metrics = profile_key_metrics
        else:
            key_metrics = choose_simple_key_metrics(df)
    else:
        key_metrics = choose_simple_key_metrics(df)

    # Match Scores berechnen, damit *_score Spalten existieren
    scored = compute_profile_scores(df, key_metrics)
    row = scored.loc[row.name]

    # Radar-Konfiguration: alle Key Metrics
    radar_metrics = {
        m: {
            "weight": cfg.get("weight", 1.0),
            "direction": cfg.get("direction", "high"),
        }
        for m, cfg in key_metrics.items()
    }

    labels, bar_vals, value_texts = get_radar_payload(
        df_context=scored,
        player_row=row,
        radar_metrics=radar_metrics,
        mode="Percentiles",
    )

    subtitle = f"{req.league} | {row.get('team', '')} | snapshot {row.get('snapshot_date', '')}"

    fig = make_radar_figure(
        title=str(row["player_name"]),
        labels=labels,
        values_0_100=bar_vals,
        value_texts=value_texts,
        subtitle=subtitle,
    )

    # Output-Ordner sicherstellen
    os.makedirs("radars", exist_ok=True)
    safe_name = str(row["player_name"]).replace(" ", "_").replace("/", "_")
    snap = str(row.get("snapshot_date", "latest")).replace(":", "-")
    file_name = f"radar_{safe_name}_{snap}.png"
    out_path = os.path.join("radars", file_name)

    fig.savefig(out_path, format="png", bbox_inches="tight", facecolor=THEME["bg"])

    return {
        "status": "ok",
        "player_name": row["player_name"],
        "team": row.get("team"),
        "league": row.get("league"),
        "snapshot_date": row.get("snapshot_date"),
        "file_path": out_path,
        # Spaeter im Cloud-Setup: z.B. "url": f"https://deine-domain/radars/{file_name}"
    }

@app.post("/percentiles")
def compute_percentiles(req: PercentileRequest):
    df = load_league_snapshot(req.league, req.snapshot_date)
    if df.empty:
        raise HTTPException(status_code=404, detail="No data for this league/snapshot")

    if "minutes" in df.columns:
        df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
        df = df.loc[df["minutes"] >= req.min_minutes].copy()

    # Nach Positionen filtern, falls gewünscht
    if req.positions:
        df = filter_by_positions(df, req.positions)
        if df.empty:
            raise HTTPException(status_code=404, detail="No players for given positions")

    # Sicherstellen, dass metrics existieren
    missing = [m for m in req.metrics if m not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing metrics in DB: {missing}")

    direction_map = req.direction_by_metric or {}
    result_rows = []

    for _, row in df.iterrows():
        row_entry = {
            "player_name": row.get("player_name"),
            "team": row.get("team"),
            "league": row.get("league"),
            "positions": row.get("positions"),
        }

        for m in req.metrics:
            direction = direction_map.get(m, "high")
            s = pd.to_numeric(df[m], errors="coerce")
            pct_series = percentile_score(s, direction=direction)
            pct_value = float(pct_series.loc[row.name]) if row.name in pct_series.index else None
            row_entry[f"{m}_percentile"] = pct_value

        result_rows.append(row_entry)

    return {
        "count": len(result_rows),
        "metrics": req.metrics,
        "data": result_rows,
    }