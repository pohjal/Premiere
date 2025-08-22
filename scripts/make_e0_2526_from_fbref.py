# scripts/make_e0_2526_from_fbref.py
import os
import sys
import datetime as dt
import pandas as pd
import numpy as np

FBREF_URL = "https://fbref.com/en/comps/9/2025-2026/schedule/2025-2026-Premier-League-Scores-and-Fixtures"
OUT_CSV   = "data/raw/E0_2526_synth.csv"

# Map FBref names -> Football-Data style names
TEAM_ALIASES = {
    "Manchester United": "Man United",
    "Manchester City": "Man City",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "Wolverhampton Wanderers": "Wolves",
    "Tottenham Hotspur": "Tottenham",
    "Brighton and Hove Albion": "Brighton",
    # add more if needed
}

def norm_team(name: str) -> str:
    return TEAM_ALIASES.get(str(name), str(name))

def to_fd_date(d) -> str:
    """Format to Football-Data date (dd/mm/yy); safe if d is NaT."""
    if pd.isna(d):
        return ""
    if isinstance(d, pd.Timestamp):
        d = d.date()
    return d.strftime("%d/%m/%y")

def fetch_fbref() -> pd.DataFrame:
    # Needs an HTML parser. If you don't have one:
    #   pip install lxml
    try:
        tables = pd.read_html(FBREF_URL, match="Scores & Fixtures")
    except ImportError:
        print("Missing HTML parser. Run: pip install lxml", file=sys.stderr)
        raise
    if not tables:
        raise RuntimeError("Could not find 'Scores & Fixtures' table on FBref page.")
    df = tables[0].copy()

    # ---- Dates ----
    # Parse; keep only rows with an actual date
    dt_parsed = pd.to_datetime(df.get("Date"), errors="coerce")
    df = df[dt_parsed.notna()].copy()
    df["date"] = dt_parsed.loc[dt_parsed.notna()].dt.date

    # ---- Teams ----
    df["HomeTeam"] = df["Home"].astype(str).map(norm_team)
    df["AwayTeam"] = df["Away"].astype(str).map(norm_team)

    # ---- Scores -> FTHG/FTAG/FTR (played rows only) ----
    score = df["Score"].astype(str)
    has_score = score.str.contains("–", na=False)  # en dash
    home_goals = pd.to_numeric(score.str.split("–").str[0], errors="coerce")
    away_goals = pd.to_numeric(score.str.split("–").str[1], errors="coerce")
    df["FTHG"] = np.where(has_score, home_goals, np.nan)
    df["FTAG"] = np.where(has_score, away_goals, np.nan)

    def ftr(row):
        if pd.isna(row["FTHG"]) or pd.isna(row["FTAG"]):
            return np.nan
        if row["FTHG"] > row["FTAG"]:
            return "H"
        if row["FTHG"] < row["FTAG"]:
            return "A"
        return "D"

    df["FTR"] = df.apply(ftr, axis=1)

    # ---- Build Football-Data style frame ----
    out = pd.DataFrame({
        "Div": "E0",
        "Date": df["date"].apply(to_fd_date),
        "Time": "",  # FBref table doesn't provide local kickoff time consistently
        "HomeTeam": df["HomeTeam"],
        "AwayTeam": df["AwayTeam"],
        "FTHG": df["FTHG"],
        "FTAG": df["FTAG"],
        "FTR": df["FTR"],
    })

    # Drop rows with empty Date or missing teams (should be rare after filtering)
    out = out[(out["Date"] != "") & out["HomeTeam"].notna() & out["AwayTeam"].notna()].copy()

    # Sort by date and de-duplicate
    out["__sort"] = pd.to_datetime(out["Date"], format="%d/%m/%y", errors="coerce")
    out = out.sort_values("__sort").drop(columns="__sort")
    out = out.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"], keep="last")

    # Ensure odds columns exist (even if empty) for pipeline compatibility
    for c in ["odds_h", "odds_d", "odds_a"]:
        if c not in out.columns:
            out[c] = np.nan

    # Final column order similar to Football-Data with our odds extras
    cols = ["Div","Date","Time","HomeTeam","AwayTeam","FTHG","FTAG","FTR","odds_h","odds_d","odds_a"]
    out = out[cols]
    return out

def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    core = fetch_fbref()
    core.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"Wrote {len(core)} rows -> {OUT_CSV}")

if __name__ == "__main__":
    main()
