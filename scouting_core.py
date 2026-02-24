import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Theme (picked from your logo)
# ------------------------------------------------------------
THEME = {
    "bg": "#001020",          # very dark navy
    "panel": "#001830",       # slightly lighter navy
    "grid": "#1C3A55",        # muted blue grid
    "text": "#EAF4FF",        # near white
    "muted_text": "#9FC3E6",  # light blue gray
    "bar": "#106090",         # main blue
    "bar_edge": "#80B0E0",    # light accent
    "segment": "#0A365A",     # subtle segment fill
    "box_bg": "#80B0E0",      # value box background
    "box_edge": "#001020",    # value box border
    "box_text": "#001020",    # value box text
}


# ------------------------------------------------------------
# Shared helpers: positions, scores, radar
# ------------------------------------------------------------
def split_positions(val) -> list[str]:
    if pd.isna(val):
        return []
    s = str(val).replace(",", ";")
    return [p.strip() for p in s.split(";") if p.strip()]


def filter_by_positions(df: pd.DataFrame, selected_positions: list[str]) -> pd.DataFrame:
    if not selected_positions:
        return df
    pos_lists = df["positions"].apply(split_positions)
    mask = pos_lists.apply(lambda ps: any(p in ps for p in selected_positions))
    return df.loc[mask].copy()


def percentile_score(series: pd.Series, direction: str = "high") -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    ranks = s.rank(pct=True)
    score = ranks * 100.0
    if direction == "low":
        score = 100.0 - score
    return score


def compute_profile_scores(df: pd.DataFrame, key_metrics: dict) -> pd.DataFrame:
    out = df.copy()

    weights = []
    metric_scores = []

    for metric, cfg in key_metrics.items():
        w = float(cfg.get("weight", 1))
        direction = cfg.get("direction", "high")

        score_col = f"{metric}_score"

        if metric not in out.columns:
            out[score_col] = np.nan
        else:
            out[score_col] = percentile_score(out[metric], direction=direction)

        weights.append(w)
        metric_scores.append(out[score_col].fillna(0) * w)

    total_weight = float(np.sum(weights)) if weights else 1.0
    out["match_score"] = (np.sum(metric_scores, axis=0) / total_weight).round(1)

    return out


# ------------------------------------------------------------
# Radar helpers
# ------------------------------------------------------------
def _looks_like_percentage(metric_name: str) -> bool:
    n = metric_name.lower()
    keywords = ["%", "pct", "percent", "completion", "success", "rate"]
    return any(k in n for k in keywords)


def compute_per90_series(df: pd.DataFrame, metric: str) -> pd.Series:
    s = pd.to_numeric(df[metric], errors="coerce")
    mins = pd.to_numeric(df["minutes"], errors="coerce").replace(0, np.nan)
    return (s / mins) * 90.0


def get_radar_payload(
    df_context: pd.DataFrame,
    player_row: pd.Series,
    radar_metrics: dict,
    mode: str,
) -> tuple[list[str], list[float], list[str]]:
    labels = list(radar_metrics.keys())

    value_texts: list[str] = []
    bar_values: list[float] = []

    for m in labels:
        direction = radar_metrics[m].get("direction", "high")

        if m not in df_context.columns:
            bar_values.append(0.0)
            value_texts.append("n/a")
            continue

        # guard: if a column is not numeric-ish, skip gracefully
        s_num = pd.to_numeric(df_context[m], errors="coerce")
        if s_num.notna().sum() == 0:
            bar_values.append(0.0)
            value_texts.append("n/a")
            continue

        if mode == "Percentiles":
            pct_series = percentile_score(df_context[m], direction=direction)
            player_pct = float(pct_series.loc[player_row.name]) if player_row.name in pct_series.index else float(np.nan)
            if not np.isfinite(player_pct):
                player_pct = float(player_row.get(f"{m}_score", 0.0))
            bar_values.append(float(np.clip(player_pct, 0, 100)))
            value_texts.append(f"{bar_values[-1]:.0f}")

        else:
            if _looks_like_percentage(m):
                per90_series = pd.to_numeric(df_context[m], errors="coerce")
                player_val = pd.to_numeric(pd.Series([player_row.get(m, np.nan)]), errors="coerce").iloc[0]
            else:
                per90_series = compute_per90_series(df_context, m)
                player_val = compute_per90_series(df_context.loc[[player_row.name]].copy(), m).iloc[0]

            pct_series = percentile_score(per90_series, direction=direction)
            player_pct = float(pct_series.loc[player_row.name]) if player_row.name in pct_series.index else float(np.nan)
            if not np.isfinite(player_pct):
                player_pct = 0.0

            bar_values.append(float(np.clip(player_pct, 0, 100)))

            if np.isfinite(player_val):
                value_texts.append(f"{player_val:.2f}")
            else:
                value_texts.append("n/a")

    return labels, bar_values, value_texts


def _wrap_two_lines(text: str, target: int = 18) -> str:
    t = str(text).strip()
    if len(t) <= target:
        return t

    mid = len(t) // 2
    spaces = [i for i, ch in enumerate(t) if ch == " "]
    if not spaces:
        return t

    split = min(spaces, key=lambda i: abs(i - mid))
    left = t[:split].strip()
    right = t[split + 1 :].strip()

    if len(left) < 4 or len(right) < 4:
        return t

    return left + "\n" + right


def _should_wrap(label: str, angle_step: float) -> bool:
    longish = len(str(label)) > 20
    tight = angle_step < 0.55
    return longish or tight


def make_radar_figure(
    title: str,
    labels: list[str],
    values_0_100: list[float],
    value_texts: list[str],
    subtitle: str = "",
) -> plt.Figure:
    N = len(labels)

    fig = plt.figure(figsize=(1080/160, 1350/160), dpi=160)
    fig.patch.set_facecolor(THEME["bg"])

    ax = plt.subplot(111, polar=True)
    ax.set_facecolor(THEME["panel"])

    # Make the radar smaller inside the canvas (more background space)
    ax.set_position([0.14, 0.10, 0.72, 0.72])

    if N == 0:
        fig.suptitle(title, fontsize=18, fontweight="bold", y=0.985, color=THEME["text"])
        if subtitle:
            fig.text(0.5, 0.935, subtitle, ha="center", va="center", fontsize=11, color=THEME["muted_text"])
        return fig

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    step = (2 * np.pi) / N
    width = step

    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)

    ax.set_ylim(0, 100)
    ax.set_xticks([])

    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=9, color=THEME["muted_text"])
    ax.set_rlabel_position(0)

    ax.yaxis.grid(True, color=THEME["grid"], linewidth=1.0, alpha=0.9)
    ax.xaxis.grid(False)

    if "polar" in ax.spines:
        ax.spines["polar"].set_color(THEME["bar_edge"])
        ax.spines["polar"].set_linewidth(1.2)

    ax.bar(
        angles,
        [100] * N,
        width=width,
        bottom=0,
        align="edge",
        color=THEME["segment"],
        alpha=0.25,
        linewidth=0,
    )

    ax.bar(
        angles,
        values_0_100,
        width=width,
        bottom=0,
        align="edge",
        color=THEME["bar"],
        alpha=0.95,
        linewidth=0,
    )

    label_r = 106
    label_r_alt = 112
    box_min_r = 10
    box_max_r = 95

    wrapped_labels = []
    for lab in labels:
        if _should_wrap(lab, step):
            wrapped_labels.append(_wrap_two_lines(lab, target=18))
        else:
            wrapped_labels.append(str(lab))

    for i, (ang, lab, v, txt) in enumerate(zip(angles, wrapped_labels, values_0_100, value_texts)):
        ang_center = ang + width / 2.0
        deg = (np.degrees(ang_center) % 360.0)

        ha = "left" if 0 <= deg < 180 else "right"

        use_alt = False
        if "\n" in lab:
            use_alt = True
        if i > 0 and ("\n" in wrapped_labels[i - 1]):
            use_alt = True
        if i < N - 1 and ("\n" in wrapped_labels[i + 1]):
            use_alt = True

        r_lab = label_r_alt if use_alt else label_r

        ax.text(
            ang_center,
            r_lab,
            lab,
            ha=ha,
            va="center",
            fontsize=9,
            rotation=0,
            color=THEME["text"],
        )

        r_val = max(box_min_r, min(box_max_r, float(v)))
        ax.text(
            ang_center,
            r_val,
            txt,
            ha="center",
            va="center",
            fontsize=8,
            color=THEME["box_text"],
            bbox=dict(
                boxstyle="round,pad=0.25",
                fc=THEME["box_bg"],
                ec=THEME["box_edge"],
                lw=0.8,
            ),
        )

    fig.suptitle(title, fontsize=22, fontweight="bold", y=0.975, color=THEME["text"])
    if subtitle:
        fig.text(0.5, 0.925, subtitle, ha="center", va="center", fontsize=12, color=THEME["muted_text"])

    return fig
