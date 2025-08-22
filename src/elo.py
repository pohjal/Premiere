# src/elo.py
import pandas as pd
import numpy as np
from dataclasses import dataclass

@dataclass
class EloConfig:
    base_elo: float = 1500.0
    k: float = 20.0                  # base K for league matches
    friendly_k: float = 5.0          # K for friendlies/extras if provided
    hfa: float = 60.0                # home field advantage in Elo points
    decay_factor_per_week: float = 0.995  # shrink (R - base) by this factor each week (~0.5%/week)
    offseason_shrink: float = 0.90   # apply at season boundary (July) to (R - base)
    promoted_offset: float = 80.0    # new-to-dataset team starts base - offset
    max_gd_for_k: int = 2            # cap goal-diff impact in K scaling
    record_only_league: bool = True  # return pre-match Elo only for league rows


def _season_key(d: pd.Timestamp | pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Return season start year (e.g., 2024 for 2024/25) for English calendar (Jul-Jun)."""
    s = pd.to_datetime(d)
    y = s.dt.year
    m = s.dt.month
    return np.where(m >= 7, y, y - 1)


def compute_elo_features(
    league_df: pd.DataFrame,
    extras_df: pd.DataFrame | None = None,
    cfg: EloConfig = EloConfig()
) -> pd.DataFrame:
    """
    Compute pre-match Elo features for league_df, optionally updating ratings with extras_df (friendlies)
    using a smaller K. Both dataframes should have columns:
        date (datetime.date or str), home, away, home_goals, away_goals (goals can be NaN for future fixtures)
    Returns a DataFrame with:
        date, home, away, home_elo_pre, away_elo_pre, elo_diff, elo_home_win_prob
    """
    # normalize columns and types
    def _norm(df: pd.DataFrame | None, is_league: bool) -> pd.DataFrame:
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=["date","home","away","home_goals","away_goals","is_league"])
        d = df.rename(columns={
            "HomeTeam":"home", "AwayTeam":"away",
            "FTHG":"home_goals", "FTAG":"away_goals",
            "Date":"date"
        }).copy()
        if "date" in d.columns:
            d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.date
        cols = ["date","home","away","home_goals","away_goals"]
        for c in cols:
            if c not in d.columns:
                d[c] = np.nan
        d["is_league"] = is_league
        d = d[["date","home","away","home_goals","away_goals","is_league"]]
        return d.dropna(subset=["date","home","away"])

    league = _norm(league_df, True)
    extras = _norm(extras_df, False)

    # combine schedule, avoiding concat with empty frames to silence FutureWarning
    frames = [league]
    if extras is not None and not extras.empty:
        frames.append(extras)
    if not frames or (len(frames) == 1 and frames[0].empty):
        return pd.DataFrame(columns=["date","home","away","home_elo_pre","away_elo_pre","elo_diff","elo_home_win_prob"])

    all_rows = pd.concat(frames, ignore_index=True)
    all_rows = all_rows.sort_values("date").reset_index(drop=True)
    all_rows["date_ts"] = pd.to_datetime(all_rows["date"])
    all_rows["season"] = _season_key(all_rows["date_ts"])

    ratings: dict[str, float] = {}
    last_seen_date: dict[str, pd.Timestamp] = {}
    seen_teams_prior_to_season: set[str] = set()
    current_season = None

    records = []  # capture pre-match Elo for every row; we'll filter to league at end if desired

    for _, r in all_rows.iterrows():
        d = pd.to_datetime(r["date"])
        h, a = str(r["home"]), str(r["away"])
        season = int(r["season"])

        # season boundary handling
        if current_season is None:
            current_season = season
        elif season != current_season:
            # off-season shrink to mean for all teams
            for t in list(ratings.keys()):
                ratings[t] = cfg.base_elo + (ratings[t] - cfg.base_elo) * cfg.offseason_shrink
            # mark all teams seen up to previous season
            seen_teams_prior_to_season.update(list(ratings.keys()))
            current_season = season

        # ensure teams initialized
        for t in [h, a]:
            if t not in ratings:
                # if team hasn't been seen in prior seasons, treat as promoted
                if t not in seen_teams_prior_to_season:
                    ratings[t] = cfg.base_elo - cfg.promoted_offset
                else:
                    ratings[t] = cfg.base_elo
            if t not in last_seen_date:
                last_seen_date[t] = d

        # apply time decay toward mean since last seen
        for t in [h, a]:
            weeks = max(0.0, (d - last_seen_date[t]).days / 7.0)
            if weeks > 0:
                ratings[t] = cfg.base_elo + (ratings[t] - cfg.base_elo) * (cfg.decay_factor_per_week ** weeks)

        # pre-match Elo snapshot
        home_pre = ratings[h]
        away_pre = ratings[a]
        elo_diff = home_pre + cfg.hfa - away_pre
        p_home = 1.0 / (1.0 + 10.0 ** (-(elo_diff) / 400.0))

        records.append({
            "date": r["date"],
            "home": h,
            "away": a,
            "home_elo_pre": home_pre,
            "away_elo_pre": away_pre,
            "elo_diff": home_pre - away_pre,
            "elo_home_win_prob": p_home,
            "is_league": r["is_league"],
        })

        # update ratings if the match has a result
        hg = r.get("home_goals", np.nan)
        ag = r.get("away_goals", np.nan)
        if pd.notna(hg) and pd.notna(ag):
            hg = float(hg); ag = float(ag)
            if hg > ag:
                s_h, s_a = 1.0, 0.0
            elif hg < ag:
                s_h, s_a = 0.0, 1.0
            else:
                s_h, s_a = 0.5, 0.5

            gd = abs(hg - ag)
            k_base = cfg.k if r["is_league"] else cfg.friendly_k
            k_eff = k_base * (1.0 + 0.5 * min(cfg.max_gd_for_k, gd))

            # expected from Elo (with HFA on home side)
            e_h = p_home
            e_a = 1.0 - e_h

            ratings[h] = ratings[h] + k_eff * (s_h - e_h)
            ratings[a] = ratings[a] + k_eff * (s_a - e_a)

        # update last seen dates
        last_seen_date[h] = d
        last_seen_date[a] = d

    out = pd.DataFrame.from_records(records)
    if cfg.record_only_league:
        out = out[out["is_league"] == True].copy()
    return out[["date","home","away","home_elo_pre","away_elo_pre","elo_diff","elo_home_win_prob"]]
