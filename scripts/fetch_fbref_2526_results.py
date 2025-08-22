import pandas as pd, os

URL = "https://fbref.com/en/comps/9/2025-2026/schedule/2025-2026-Premier-League-Scores-and-Fixtures"

def main():
    os.makedirs("data/raw", exist_ok=True)
    # Grab the Scores & Fixtures table
    tables = pd.read_html(URL, match="Scores & Fixtures")
    df = tables[0]

    # Keep played matches only (Score like '2–1'); FBref uses an en dash
    m = df["Score"].astype(str).str.contains("–", na=False)
    df = df[m].copy()

    # Parse
    df["date"] = pd.to_datetime(df["Date"]).dt.date
    hg, ag = df["Score"].str.split("–", expand=True)[0], df["Score"].str.split("–", expand=True)[1]
    df["home"] = df["Home"]
    df["away"] = df["Away"]
    df["home_goals"] = pd.to_numeric(hg, errors="coerce")
    df["away_goals"] = pd.to_numeric(ag, errors="coerce")

    out = df[["date","home","away","home_goals","away_goals"]].dropna()
    out_path = "data/raw/E0_fbref_2526_results.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out)} rows -> {out_path}")

if __name__ == "__main__":
    main()
