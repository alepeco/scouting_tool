import io
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import sqlite3
from scouting_core import (
    THEME,
    split_positions,
    filter_by_positions,
    compute_profile_scores,
    get_radar_payload,
    make_radar_figure,
)

DB_PATH = "scouting.db"


def get_connection():
    # check_same_thread=False so Streamlit kann die Connection teilen
    return sqlite3.connect(DB_PATH, check_same_thread=False)


@st.cache_data
def list_leagues() -> list[str]:
    con = get_connection()
    try:
        df = pd.read_sql_query(
            "SELECT DISTINCT league FROM player_stats ORDER BY league",
            con,
        )
    finally:
        con.close()
    return df["league"].dropna().astype(str).tolist()


@st.cache_data
def list_snapshots_for_league(league: str) -> list[str]:
    con = get_connection()
    try:
        df = pd.read_sql_query(
            """
            SELECT DISTINCT snapshot_date
            FROM player_stats
            WHERE league = ?
            ORDER BY snapshot_date
            """,
            con,
            params=(league,),
        )
    finally:
        con.close()

    return df["snapshot_date"].dropna().astype(str).tolist()


@st.cache_data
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
            # latest snapshot for that league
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

    # Clean headers just in case
    df.columns = (
        df.columns
        .map(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    return df


st.set_page_config(page_title="Scouting Profile Matcher", layout="wide")


@st.cache_data
def load_profiles(path: str = "profiles.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------
# App UI
# ------------------------------------------------------------
st.title("Football Scouting: Profile Matcher")

# 1) Check that DB has data
leagues = list_leagues()
if not leagues:
    st.error("Keine Daten in der Datenbank. Bitte zuerst mit import_excel_to_db.py ein Excel importieren.")
    st.stop()

# 2) Let user pick league and snapshot
left_top, right_top = st.columns([1, 1])

with left_top:
    selected_league = st.selectbox("League", leagues)

with right_top:
    snapshots = list_snapshots_for_league(selected_league)
    if snapshots:
        default_snapshot = snapshots[-1]  # latest
        selected_snapshot = st.selectbox(
            "Snapshot date",
            snapshots,
            index=snapshots.index(default_snapshot),
        )
    else:
        selected_snapshot = None

# 3) Load data for that league + snapshot
df_raw = load_league_snapshot(selected_league, selected_snapshot)

if df_raw.empty:
    st.error("Keine Daten fuer diese Liga/Snapshot gefunden.")
    st.stop()

# Clean headers to avoid hidden whitespace or weird BOM characters
df_raw.columns = (
    df_raw.columns
    .map(str)
    .str.replace("\ufeff", "", regex=False)
    .str.strip()
)

if df_raw.empty:
    st.error("Keine Daten gefunden.")
    st.stop()

# Basic sanity check
required = ["player_name", "positions", "minutes"]
missing = [c for c in required if c not in df_raw.columns]
if missing:
    st.error(f"Datenbank ungueltig. Fehlende Pflichtfelder: {missing}")
    st.stop()

df_raw["minutes"] = pd.to_numeric(df_raw["minutes"], errors="coerce").fillna(0)

work0 = df_raw.copy()

profiles = {}
try:
    profiles = load_profiles()
except FileNotFoundError:
    st.warning("profiles.json nicht gefunden. Du kannst Custom Profile nutzen oder eine profiles.json erstellen.")

left, right = st.columns([1, 2])

# important: snapshot_date is "known", not a metric
base_known = {"player_name", "team", "league", "age", "minutes", "positions", "snapshot_date"}
metric_candidates_global = [c for c in work0.columns if c not in base_known]

with left:
    st.subheader("Profil")

    profile_names = ["Custom"] + sorted(list(profiles.keys()))
    chosen_profile = st.selectbox("Profil auswählen", profile_names)

    if chosen_profile != "Custom":
        p = profiles[chosen_profile]
        selected_positions = st.multiselect(
            "Positionen",
            p.get("positions", []),
            default=p.get("positions", []),
        )
        info_metrics = p.get("info_metrics", [])
        key_metrics = p.get("key_metrics", {})
    else:
        all_positions_guess = sorted({pos for x in work0["positions"].dropna() for pos in split_positions(x)})
        selected_positions = st.multiselect("Positionen", all_positions_guess)

        info_metrics = st.multiselect("Info Metrics", [c for c in work0.columns if c not in {"positions"}])

        st.caption("Key Metrics: Spalten wählen, Gewicht setzen, Richtung wählen (high oder low).")
        chosen_key_cols = st.multiselect("Key Metric Spalten", metric_candidates_global)

        key_metrics = {}
        for col in chosen_key_cols:
            c1, c2 = st.columns([1, 1])
            with c1:
                w = st.number_input(f"Weight: {col}", min_value=0.0, value=1.0, step=0.5)
            with c2:
                direction = st.selectbox(f"Direction: {col}", ["high", "low"], index=0)
            key_metrics[col] = {"weight": w, "direction": direction}

    st.subheader("Filter")

    max_minutes = int(work0["minutes"].max()) if len(work0) else 0
    min_minutes = st.slider("Minuten mindestens", 0, max_minutes, min(300, max_minutes))

    if "league" in work0.columns:
        leagues_for_filter = sorted([x for x in work0["league"].dropna().astype(str).unique().tolist() if x.strip()])
        selected_leagues = st.multiselect("Ligen (optional)", leagues_for_filter, default=leagues_for_filter)
    else:
        selected_leagues = None

    if "age" in work0.columns:
        age_min = int(pd.to_numeric(work0["age"], errors="coerce").dropna().min()) if work0["age"].notna().any() else 0
        age_max = int(pd.to_numeric(work0["age"], errors="coerce").dropna().max()) if work0["age"].notna().any() else 0
        if age_max >= age_min:
            age_range = st.slider("Alter (optional)", age_min, age_max, (age_min, age_max))
        else:
            age_range = None
    else:
        age_range = None

with right:
    st.subheader("Ergebnis")

    work = work0.copy()
    work = work.loc[work["minutes"] >= min_minutes].copy()

    if selected_leagues is not None and "league" in work.columns and len(selected_leagues) > 0:
        work = work.loc[work["league"].astype(str).isin(selected_leagues)].copy()

    if age_range is not None and "age" in work.columns:
        ages = pd.to_numeric(work["age"], errors="coerce")
        work = work.loc[ages.between(age_range[0], age_range[1], inclusive="both")].copy()

    work = filter_by_positions(work, selected_positions)

    if len(work) == 0:
        st.warning("Keine Spieler nach Filter übrig.")
        st.stop()

    if not key_metrics:
        st.warning("Keine Key Metrics definiert. Bitte im Profil Key Metrics setzen oder Custom nutzen.")
        st.stop()

    scored = compute_profile_scores(work, key_metrics)
    scored = scored.sort_values("match_score", ascending=False)

    base_cols = ["player_name", "positions", "minutes"]
    for c in ["team", "league", "age"]:
        if c in scored.columns and c not in base_cols:
            base_cols.append(c)

    info_cols = [c for c in info_metrics if c in scored.columns and c not in base_cols]
    metric_score_cols = [f"{m}_score" for m in key_metrics.keys() if f"{m}_score" in scored.columns]

    show_cols = base_cols + info_cols + ["match_score"] + metric_score_cols
    show_cols = [c for c in show_cols if c in scored.columns]

    st.dataframe(scored[show_cols].reset_index(drop=True), use_container_width=True, height=520)

    st.divider()
    st.subheader("Spieler Detail")

    pick = st.selectbox("Spieler wählen", scored["player_name"].astype(str).tolist())
    row = scored.loc[scored["player_name"].astype(str) == str(pick)].iloc[0]

    st.metric("Match Score", f"{row['match_score']}/100")
    st.progress(int(max(0, min(100, float(row["match_score"])))))


    st.markdown("### Radar")
    radar_mode = st.radio(
        "Radar Mode",
        ["Percentiles", "Per 90 Values"],
        horizontal=True,
        index=0,
    )

    # ------------------------------------------------------------
    # NEW: Radar selection that includes key metrics + ordering/grouping
    # ------------------------------------------------------------
    st.markdown("### Radar Setup")

    def _is_numericish_series(s: pd.Series) -> bool:
        return pd.to_numeric(s, errors="coerce").notna().any()

    # Candidates: exclude only fields that are clearly not radar metrics
    radar_candidates = [
        c for c in work0.columns
        if c not in {"player_name", "positions", "team", "league", "snapshot_date"} and _is_numericish_series(work0[c])
    ]

    default_selected = list(key_metrics.keys())

    radar_selected = st.multiselect(
        "Radar-Metriken auswählen",
        options=radar_candidates,
        default=[m for m in default_selected if m in radar_candidates],
        help="Key Metrics sind standardmässig selektiert. Du kannst zusätzliche Metriken hinzufügen.",
    )

    # Enforce: key metrics must remain selected so you always see them on the radar
    missing_keys = [m for m in key_metrics.keys() if m in radar_candidates and m not in radar_selected]
    if missing_keys:
        st.warning(f"Key Metrics können im Radar nicht abgewählt werden: {missing_keys}")
        radar_selected = list(dict.fromkeys(radar_selected + missing_keys))

    cfg_rows = []
    for m in radar_selected:
        is_key = m in key_metrics
        cfg_rows.append(
            {
                "metric": m,
                "is_key_metric": is_key,
                "show": True,
                "category": "Key" if is_key else "Extra",
                "order": 10 if is_key else 20,
                "direction": key_metrics.get(m, {}).get("direction", "high"),
                "weight_for_score": float(key_metrics.get(m, {}).get("weight", 0.0)),
            }
        )

    radar_cfg = pd.DataFrame(cfg_rows)

    st.caption("Kategorie und Order bestimmen die Reihenfolge im Radar. Kleinere Order kommt zuerst.")
    edited = st.data_editor(
        radar_cfg,
        use_container_width=True,
        hide_index=True,
        column_config={
            "metric": st.column_config.TextColumn("Metric", disabled=True),
            "is_key_metric": st.column_config.CheckboxColumn("Key", disabled=True),
            "show": st.column_config.CheckboxColumn("Im Radar"),
            "category": st.column_config.TextColumn("Kategorie", help="Z.B. Passing, Shooting, Defending, Carrying"),
            "order": st.column_config.NumberColumn("Order", min_value=0, step=1),
            "direction": st.column_config.SelectboxColumn("Direction", options=["high", "low"]),
            "weight_for_score": st.column_config.NumberColumn("Weight (nur Match Score)", disabled=True),
        },
        key="radar_cfg_editor",
    )

    edited = edited.loc[edited["show"] == True].copy()
    edited["category"] = edited["category"].fillna("").astype(str)
    edited["order"] = pd.to_numeric(edited["order"], errors="coerce").fillna(9999).astype(int)
    edited = edited.sort_values(["category", "order", "metric"], ascending=[True, True, True])

    radar_metrics = {}
    for _, r in edited.iterrows():
        m = r["metric"]
        radar_metrics[m] = {
            "weight": float(key_metrics.get(m, {}).get("weight", 0.0)),
            "direction": str(r.get("direction", "high")),
        }
    # ------------------------------------------------------------

    ctx = work.copy()

    labels, bar_vals, value_texts = get_radar_payload(
        df_context=ctx,
        player_row=row,
        radar_metrics=radar_metrics,
        mode=radar_mode,
    )

    subtitle = "Bars: 0 to 100 Percentile"
    if radar_mode == "Per 90 Values":
        subtitle = "Bars: 0 to 100 Percentile, Value-box: Per 90"

    fig = make_radar_figure(
        title=str(row["player_name"]),
        labels=labels,
        values_0_100=bar_vals,
        value_texts=value_texts,
        subtitle=subtitle,
    )

    st.pyplot(fig, use_container_width=True)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=THEME["bg"])
    buf.seek(0)

    st.download_button(
        label="Export Radar als PNG",
        data=buf,
        file_name=f"radar_{str(row['player_name']).replace(' ', '_')}_{radar_mode.replace(' ', '_').lower()}.png",
        mime="image/png",
        use_container_width=False,
    )

    st.divider()

    breakdown = []
    for m, cfg in key_metrics.items():
        breakdown.append(
            {
                "metric": m,
                "raw": row.get(m, np.nan),
                "score_0_100": row.get(f"{m}_score", np.nan),
                "weight": cfg.get("weight", 1),
                "direction": cfg.get("direction", "high"),
            }
        )

    st.write("Key Metric Breakdown")
    st.dataframe(pd.DataFrame(breakdown), use_container_width=True)