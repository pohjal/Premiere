# src/features.py
import pandas as pd
import numpy as np
from dateutil import parser

# =========================
# CONFIG
# =========================
ROLL_N = 5                  # legacy simple rolling window (kept for ablation)
EWM_HALFLIFE = 6            # matches half-life for EWMA form
CONGESTION_WINDOWS = (7,14,21)  # days windows for congestion counters

# Team-name aliases to keep sources consistent (Football-Data, FBref, etc.)
TEAM_ALIASES = {
    "Manchester Utd": "Man United",
    "Manchester United": "Man United",
    "Manchester City": "Man City",
    "Newcastle Utd": "Newcastle",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "Nott'ham Forest": "Nott'm Forest",
    "Wolverhampton": "Wolves",
    "Wolverhampton Wanderers": "Wolves",
    "Tottenham Hotspur": "Tottenham",
    "Brighton and Hove Albion": "Brighton",
    "West Ham United": "West Ham",
}

def normalize_team_name(x: str) -> str:
    return TEAM_ALIASES.get(str(x), str(x))


# =========================
# Helpers
# =========================
def _tidy_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map Football-Data columns to our canonical names."""
    rename_map = {
        "Div": "Div",
        "HomeTeam": "home",
        "AwayTeam": "away",
        "FTHG": "home_goals",
        "FTAG": "away_goals",
        "FTR": "result",
        "HS": "home_shots",
        "AS": "away_shots",
        "HST": "home_shots_ot",
        "AST": "away_shots_ot",
        "B365H": "odds_h",
        "B365D": "odds_d",
        "B365A": "odds_a",
    }
    df = df.rename(columns=rename_map)
    if "home" in df.columns:
        df["home"] = df["home"].map(normalize_team_name)
    if "away" in df.columns:
        df["away"] = df["away"].map(normalize_team_name)
    return df


def _parse_date(x):
    try:
        return parser.parse(str(x), dayfirst=True).date()
    except Exception:
        return pd.NaT


# =========================
# Public API: load_matches
# =========================
def load_matches(csv_paths: list[str], div_filter: str = "E0") -> pd.DataFrame:
    """Read Football-Data (and compatible) CSVs; optionally keep only one division (E0=PL)."""
    frames = []
    for p in csv_paths:
        df = pd.read_csv(p)
        if div_filter and "Div" in df.columns:
            df = df[df["Div"] == div_filter].copy()
        df = _tidy_columns(df)

        if "date" in df.columns:
            df["date"] = df["date"].apply(_parse_date)
        elif "Date" in df.columns:
            df["date"] = df["Date"].apply(_parse_date)
        else:
            df["date"] = pd.NaT

        frames.append(df)

    if not frames:
        return pd.DataFrame(columns=["date","home","away"])

    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["date","home","away"]).sort_values("date").reset_index(drop=True)

    keep = [
        "date", "home", "away",
        "home_goals", "away_goals", "result",
        "home_shots", "away_shots", "home_shots_ot", "away_shots_ot",
        "odds_h", "odds_d", "odds_a",
    ]
    existing = [c for c in keep if c in df.columns]
    df = df[existing + (["Div"] if "Div" in df.columns else [])]

    # derive result if missing but goals exist
    if "result" not in df.columns and {"home_goals","away_goals"}.issubset(df.columns):
        def _res(r):
            if pd.isna(r["home_goals"]) or pd.isna(r["away_goals"]):
                return np.nan
            if r["home_goals"] > r["away_goals"]:
                return "H"
            if r["home_goals"] < r["away_goals"]:
                return "A"
            return "D"
        df["result"] = df.apply(_res, axis=1)

    # remove duplicated matches across files
    dup_keys = [c for c in ["date","home","away","home_goals","away_goals"] if c in df.columns]
    if dup_keys:
        df = df.drop_duplicates(subset=dup_keys, keep="first")

    return df


# =========================
# Long format + features
# =========================
def _long_from_matches(df_matches: pd.DataFrame) -> pd.DataFrame:
    """Home/away to long format per team per match, plus basic outcomes."""
    for col in ["home_shots","away_shots","home_shots_ot","away_shots_ot"]:
        if col not in df_matches.columns:
            df_matches[col] = np.nan

    home_rows = pd.DataFrame({
        "date": df_matches["date"],
        "team": df_matches["home"],
        "opp": df_matches["away"],
        "is_home": 1,
        "goals_for": df_matches.get("home_goals"),
        "goals_against": df_matches.get("away_goals"),
        "shots": df_matches.get("home_shots"),
        "shots_ot": df_matches.get("home_shots_ot"),
    })
    away_rows = pd.DataFrame({
        "date": df_matches["date"],
        "team": df_matches["away"],
        "opp": df_matches["home"],
        "is_home": 0,
        "goals_for": df_matches.get("away_goals"),
        "goals_against": df_matches.get("home_goals"),
        "shots": df_matches.get("away_shots"),
        "shots_ot": df_matches.get("away_shots_ot"),
    })
    long_df = pd.concat([home_rows, away_rows], ignore_index=True)

    # outcomes for points
    long_df["win"] = (long_df["goals_for"] > long_df["goals_against"]).astype(float)
    long_df["draw"] = (long_df["goals_for"] == long_df["goals_against"]).astype(float)
    long_df["loss"] = (long_df["goals_for"] < long_df["goals_against"]).astype(float)
    long_df["points"] = long_df["win"] * 3 + long_df["draw"] * 1

    return long_df


def _add_rolling_and_ewma(long_df: pd.DataFrame) -> pd.DataFrame:
    """Compute legacy rolling means (window=ROLL_N) + EWMA (half-life=EWM_HALFLIFE) per team."""
    long_df = long_df.sort_values(["team","date"]).copy()
    grp = long_df.groupby("team", group_keys=False)

    # Ensure numeric columns exist
    for c in ["goals_for","goals_against","shots","shots_ot","points"]:
        if c not in long_df.columns:
            long_df[c] = np.nan

    # --- Legacy simple rolling averages (shifted) ---
    for col in ["goals_for","goals_against","shots","shots_ot","points"]:
        long_df[f"{col}_avg_{ROLL_N}"] = grp[col].apply(
            lambda s: s.shift(1).rolling(ROLL_N, min_periods=1).mean()
        )

    # --- EWMA (recency-weighted) with half-life in number of matches ---
    for col, short in [
        ("goals_for","gf"),
        ("goals_against","ga"),
        ("shots","shots"),
        ("shots_ot","shots_ot"),
        ("points","points"),
    ]:
        long_df[f"{short}_ewm_h{EWM_HALFLIFE}"] = grp[col].apply(
            lambda s: s.shift(1).ewm(halflife=EWM_HALFLIFE, min_periods=1, adjust=False).mean()
        )

    return long_df


def _counts_in_windows_per_team(dates: pd.Series, windows_days=CONGESTION_WINDOWS) -> dict[int, np.ndarray]:
    """
    For a sorted per-team date series, return counts of prior matches in the last K days for each K.
    Efficient O(n log n) using searchsorted.
    """
    dts = pd.to_datetime(dates.values)
    ords = dts.view("int64")  # nanosecond ints
    res = {}
    for win in windows_days:
        # for each index i, count dates in (d_i - win_days, d_i) using binary search
        delta = np.int64(win) * 24 * 3600 * 10**9
        left_idx = np.searchsorted(ords, ords - delta, side="left")
        idx = np.arange(len(ords), dtype=int)
        res[win] = idx - left_idx  # number of prior matches strictly within window
    return res


def _add_rest_and_congestion(long_df: pd.DataFrame) -> pd.DataFrame:
    """Add days since last match, matches in last 7/14/21 days, congestion flags."""
    long_df = long_df.sort_values(["team","date"]).copy()
    long_df["date_ts"] = pd.to_datetime(long_df["date"])

    # Days since last match
    long_df["days_since_last"] = (
        long_df.groupby("team")["date_ts"].diff().dt.days.fillna(np.nan)
    )

    # Matches in rolling day windows (per team)
    res_7 = np.empty(len(long_df)); res_14 = np.empty(len(long_df)); res_21 = np.empty(len(long_df))
    for team, idx in long_df.groupby("team").indices.items():
        sub = long_df.iloc[idx]
        counts = _counts_in_windows_per_team(sub["date_ts"])
        res_7[idx] = counts[7]
        res_14[idx] = counts[14]
        res_21[idx] = counts[21]

    long_df["matches_7d"] = res_7
    long_df["matches_14d"] = res_14
    long_df["matches_21d"] = res_21
    long_df["congested_7d"] = (long_df["matches_7d"] >= 2).astype(float)

    long_df = long_df.drop(columns=["date_ts"])
    return long_df


def _add_sos_from_elo(long_df: pd.DataFrame, df_matches: pd.DataFrame, extras: pd.DataFrame | None) -> pd.DataFrame:
    """
    Merge opponent Elo pre-match into long_df, then compute EWMA of opponent Elo as SoS.
    """
    try:
        from elo import compute_elo_features
    except Exception:
        # If Elo module missing, skip SoS
        return long_df

    # Prepare extras subset if provided
    extras_small = None
    if extras is not None and len(extras):
        extras_small = extras.rename(columns={
            "HomeTeam":"home","AwayTeam":"away","FTHG":"home_goals","FTAG":"away_goals","Date":"date"
        })[["date","home","away","home_goals","away_goals"]].copy()
        extras_small["date"] = extras_small["date"].apply(_parse_date)
        extras_small["home"] = extras_small["home"].map(normalize_team_name)
        extras_small["away"] = extras_small["away"].map(normalize_team_name)

    elo_df = compute_elo_features(
        df_matches[["date","home","away","home_goals","away_goals"]],
        extras_df=extras_small
    )  # columns: date, home, away, home_elo_pre, away_elo_pre, ...

    if elo_df.empty:
        return long_df

    # Join per team/side to get team & opponent elo at that match
    home_part = long_df[long_df["is_home"] == 1].merge(
        elo_df.rename(columns={"home":"team","away":"opp"}),
        on=["date","team","opp"], how="left"
    )
    away_part = long_df[long_df["is_home"] == 0].merge(
        elo_df.rename(columns={"home":"opp","away":"team"}),
        on=["date","team","opp"], how="left"
    )
    long2 = pd.concat([home_part, away_part], ignore_index=True)

    # Derive team/opponent elo pre
    long2["team_elo_pre"] = np.where(long2["is_home"] == 1, long2["home_elo_pre"], long2["away_elo_pre"])
    long2["opp_elo_pre"]  = np.where(long2["is_home"] == 1, long2["away_elo_pre"], long2["home_elo_pre"])

    # EWMA of opponent Elo (recency-weighted SoS)
    long2 = long2.sort_values(["team","date"])
    long2["opp_elo_ewm_h6"] = long2.groupby("team", group_keys=False)["opp_elo_pre"].apply(
        lambda s: s.shift(1).ewm(halflife=EWM_HALFLIFE, min_periods=1, adjust=False).mean()
    )

    return long2


# =========================
# Build match-level features
# =========================
def build_features(df_matches: pd.DataFrame, extras: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Create match-level feature table with:
      - home/away EWMA + rolling stats
      - rest & congestion features
      - SoS from opponent Elo (plus Elo match-level features)
      - odds + market implied probabilities
    df_matches: league matches (with labels)
    extras: optional extra matches (e.g., pre-season) used ONLY for rolling/EWMA/rest and Elo updates
    """
    base_long = _long_from_matches(df_matches)

    # include extras for long-form stats (do not contribute to targets)
    if extras is not None and len(extras):
        ex = extras.rename(columns={
            "HomeTeam":"home","AwayTeam":"away","FTHG":"home_goals","FTAG":"away_goals","Date":"date"
        }).copy()
        ex["date"] = ex["date"].apply(_parse_date)
        ex["home"] = ex["home"].map(normalize_team_name)
        ex["away"] = ex["away"].map(normalize_team_name)
        ex = ex.dropna(subset=["date","home","away"])
        # pad missing shot columns
        ex["home_shots"] = np.nan; ex["away_shots"] = np.nan
        ex["home_shots_ot"] = np.nan; ex["away_shots_ot"] = np.nan
        long_all = _long_from_matches(pd.concat([
            df_matches[["date","home","away","home_goals","away_goals","home_shots","away_shots","home_shots_ot","away_shots_ot"]].copy(),
            ex[["date","home","away","home_goals","away_goals","home_shots","away_shots","home_shots_ot","away_shots_ot"]]
        ], ignore_index=True))
    else:
        long_all = base_long

    # Add EWMA & legacy rolling
    long_all = _add_rolling_and_ewma(long_all)

    # Add rest & congestion
    long_all = _add_rest_and_congestion(long_all)

    # Add SoS using Elo (opponent Elo & its EWMA)
    long_all = _add_sos_from_elo(long_all, df_matches, extras)

    # Collect feature columns from long_all
    drop_from_long = {"team","opp","is_home","goals_for","goals_against","shots","shots_ot","win","draw","loss","points","date"}
    long_feature_cols = [c for c in long_all.columns if c not in drop_from_long]

    # Split into home/away feature tables with prefixes
    home_feat = long_all[long_all["is_home"] == 1][["team","date"] + long_feature_cols].copy()
    home_feat = home_feat.rename(columns=lambda c: c if c in ["team","date"] else f"h_{c}")
    away_feat = long_all[long_all["is_home"] == 0][["team","date"] + long_feature_cols].copy()
    away_feat = away_feat.rename(columns=lambda c: c if c in ["team","date"] else f"a_{c}")

    # Start merged table
    merged = df_matches[["date","home","away"]].copy()

    # Merge HOME features
    merged = merged.merge(
        home_feat,
        left_on=["home","date"],
        right_on=["team","date"],
        how="left"
    ).drop(columns=["team"], errors="ignore")

    # Merge AWAY features
    merged = merged.merge(
        away_feat.rename(columns={"team":"away_team"}),
        left_on=["away","date"],
        right_on=["away_team","date"],
        how="left"
    ).drop(columns=["away_team"], errors="ignore")

    # ---- Odds & market probabilities (if present) ----
    odds_cols = [c for c in ["odds_h","odds_d","odds_a"] if c in df_matches.columns]
    if odds_cols:
        merged = merged.merge(
            df_matches[["date","home","away"] + odds_cols],
            on=["date","home","away"], how="left"
        )

    if all(c in merged.columns for c in ["odds_h","odds_d","odds_a"]):
        eps = 1e-9
        imp_h = 1.0 / (merged["odds_h"] + eps)
        imp_d = 1.0 / (merged["odds_d"] + eps)
        imp_a = 1.0 / (merged["odds_a"] + eps)
        over = imp_h + imp_d + imp_a
        merged["mkt_p_h"] = imp_h / over
        merged["mkt_p_d"] = imp_d / over
        merged["mkt_p_a"] = imp_a / over

    # ---- Match-level Elo features (pre-match), merged by keys ----
    try:
        from elo import compute_elo_features
        extras_small = None
        if extras is not None and len(extras):
            extras_small = extras.rename(columns={
                "HomeTeam":"home","AwayTeam":"away","FTHG":"home_goals","FTAG":"away_goals","Date":"date"
            })[["date","home","away","home_goals","away_goals"]].copy()
            extras_small["date"] = extras_small["date"].apply(_parse_date)
            extras_small["home"] = extras_small["home"].map(normalize_team_name)
            extras_small["away"] = extras_small["away"].map(normalize_team_name)

        elo_df = compute_elo_features(
            df_matches[["date","home","away","home_goals","away_goals"]],
            extras_df=extras_small
        )
        merged = merged.merge(elo_df, on=["date","home","away"], how="left")
    except Exception:
        merged["home_elo_pre"] = np.nan
        merged["away_elo_pre"] = np.nan
        merged["elo_diff"] = np.nan
        merged["elo_home_win_prob"] = np.nan

    # ---- Target ----
    if "result" in df_matches.columns:
        merged["target"] = df_matches["result"].values
    elif {"home_goals","away_goals"}.issubset(df_matches.columns):
        def _res2(r):
            if pd.isna(r["home_goals"]) or pd.isna(r["away_goals"]): return np.nan
            if r["home_goals"] > r["away_goals"]: return "H"
            if r["home_goals"] < r["away_goals"]: return "A"
            return "D"
        merged["target"] = df_matches.apply(_res2, axis=1)
    else:
        merged["target"] = np.nan

    # ---- Drop rows with no history at all (keep early season if at least some features exist) ----
    hist_cols = [c for c in merged.columns if c.startswith(("h_","a_"))]
    merged = merged.dropna(subset=hist_cols, how="any")

    return merged


# =========================
# Fixtures preparation for predict.py
# =========================
def prepare_fixtures(fixtures_csv: str, history_df: pd.DataFrame) -> pd.DataFrame:
    """
    fixtures_csv: CSV with columns Date,HomeTeam,AwayTeam (or date,home,away).
    history_df: output of build_features() on historical matches.
    """
    fix = pd.read_csv(fixtures_csv)
    fix = fix.rename(columns={"HomeTeam": "home", "AwayTeam": "away"})
    if "date" in fix.columns:
        fix["date"] = fix["date"].apply(_parse_date)
    elif "Date" in fix.columns:
        fix["date"] = fix["Date"].apply(_parse_date)
    else:
        raise ValueError("Fixtures CSV must include a 'Date' column.")
    fix["home"] = fix["home"].map(normalize_team_name)
    fix["away"] = fix["away"].map(normalize_team_name)

    hist = history_df.sort_values("date").copy()
    rows = []
    for _, r in fix.iterrows():
        home_row = hist[(hist["home"] == r["home"]) & (hist["date"] < r["date"])].tail(1)
        away_row = hist[(hist["away"] == r["away"]) & (hist["date"] < r["date"])].tail(1)
        if home_row.empty or away_row.empty:
            continue

        row = pd.DataFrame({"date": [r["date"]], "home": [r["home"]], "away": [r["away"]]})
        # copy prefixed historical features
        for c in hist.columns:
            if c.startswith("h_"):
                row[c] = home_row.iloc[0][c]
            elif c.startswith("a_"):
                row[c] = away_row.iloc[0][c]
        # carry Elo/odds if present on the last seen row for home (reasonable proxy)
        for c in ["odds_h","odds_d","odds_a","home_elo_pre","away_elo_pre","elo_diff","elo_home_win_prob"]:
            if c in hist.columns and pd.notna(home_row.iloc[0].get(c, np.nan)):
                row[c] = home_row.iloc[0][c]

        rows.append(row)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
