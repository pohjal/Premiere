# Premier League Match Outcome Predictor

End-to-end pipeline to predict **Home / Draw / Away** probabilities for Premier League fixtures.

It uses:
- **Team Elo** with decay + off-season shrink
- **Recency-weighted form (EWMA)** for goals/shots/points
- **Rest & congestion** features (days since last match, matches in last 7/14/21 days)
- **Strength of schedule (SoS)** via **opponent Elo**
- **Two-stage modeling**: a **draw detector** + a **conditional H|¬D** winner model
- Optional **blend** with a multiclass baseline model for stability

---

## Project structure

```
.
├─ data/
│  ├─ raw/          # Football-Data E0 CSVs (one or more seasons)
│  └─ extras/       # (optional) friendlies/cups CSVs: Date,HomeTeam,AwayTeam,FTHG,FTAG
├─ models/
│  └─ pl_outcome_xgb.joblib   # trained model pack (created by train.py)
├─ predictions/
│  └─ preds.csv     # predictions (created by predict.py, optional)
├─ src/
│  ├─ features.py   # feature engineering (Elo, EWMA, Rest, SoS, odds)
│  ├─ elo.py        # Elo computation
│  ├─ draw_model.py # calibrated binary models + two-stage combiner
│  ├─ train.py      # trains two-stage + baseline and saves model pack
│  └─ predict.py    # loads model pack and predicts upcoming fixtures
└─ data/fixtures/
   └─ next_round.csv # upcoming fixtures (Date,HomeTeam,AwayTeam)
```

---

## Setup

**Python:** 3.10+ recommended (works on 3.11/3.12/3.13).

```powershell
# from repo root (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -U pip
pip install numpy pandas scikit-learn xgboost python-dateutil joblib
```

> If you later scrape FBref/HTML, you may also need: `pip install lxml`.

---

## Data

### Required (historical league data)
Place **Football-Data** CSVs in `data/raw/`. For PL use division **E0**.

Examples:
```powershell
curl -L -o data/raw/E0_2324.csv https://www.football-data.co.uk/mmz4281/2324/E0.csv
curl -L -o data/raw/E0_2425.csv https://www.football-data.co.uk/mmz4281/2425/E0.csv
```

The loader keeps only `Div == E0` and maps columns like:
- `Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, HS, AS, HST, AST, B365H/B365D/B365A`

### Optional (extras for form/Elo updates)
Put **friendlies/cups** in `data/extras/` with columns:
```
Date, HomeTeam, AwayTeam, FTHG, FTAG
```
These are **not** used as training labels, only to update rolling/Elo context.

### Fixtures to predict
CSV at e.g. `data/fixtures/next_round.csv`:
```
Date,HomeTeam,AwayTeam
2025-08-23,Leeds,Everton
```

Team names are normalized (e.g., `Manchester Utd` → `Man United`).

---

## Train

```powershell
python src/train.py --raw_dir data/raw --model_out models/pl_outcome_xgb.joblib
```

What it does:
- Builds features from `data/raw` (and `data/extras` if present)
- Trains:
  - **Draw model** (binary, calibrated via Platt)
  - **Conditional winner model** for **H vs A given not draw** (binary, calibrated)
  - **Baseline multiclass** model (stability)
- Runs **walk-forward CV** and prints **LogLoss** and **Brier**
- Saves a single **model pack** to `models/pl_outcome_xgb.joblib`

---

## Predict

```powershell
python src/predict.py --fixtures_csv data/fixtures/next_round.csv --out_csv predictions/preds.csv
```

Output columns:
- `p_A, p_D, p_H` – probabilities for Away / Draw / Home (sum to 1)
- `pred` – class with highest probability
- `conf` – that probability

Example:
```
date,home,away,p_A,p_D,p_H,pred,conf
2025-08-23,Leeds,Everton,0.560929,0.233315,0.205756,A,0.560929
```

---

## Features (what goes into the model)

- **Elo (pre-match)**
  - `home_elo_pre, away_elo_pre, elo_diff, elo_home_win_prob`
  - Weekly decay to mean, off-season shrink, goal-diff scaling (capped), promoted offset

- **EWMA recency (half-life = 6 matches)**
  - For each team: goals for/against, shots, shots on target, points
  - Prefixed as `h_…` / `a_…` (home/away)

- **Rest & congestion**
  - `days_since_last`, `matches_7d`, `matches_14d`, `matches_21d`, `congested_7d`

- **Strength of schedule (SoS)**
  - `opp_elo_pre`, `opp_elo_ewm_h6`

- **Odds (if present)**
  - `odds_h, odds_d, odds_a` + de-vigged market implied probs `mkt_p_h/d/a`

> All per-team statistics are **shifted** to avoid leakage (only info available **before** kickoff).

---

## Modeling approach

**Two-stage decomposition (recommended):**
1) **Draw model** → \( P(D) \)
2) **Conditional winner model** → \( q_H = P(H \mid \neg D) \)
3) Combine:
   \[
   P(H) = (1 - P(D)) \cdot q_H,\quad
   P(A) = 1 - P(D) - P(H)
   \]
Both binary heads are **Platt-calibrated** on a chronological holdout.

**Blend:** final probabilities = `alpha * two_stage + (1 - alpha) * multiclass_baseline`  
Default `alpha = 0.6` (tune 0.5–0.7).

---

## Configuration knobs

- **`src/features.py`**
  - `EWM_HALFLIFE` (default **6**) – recency weight (by matches)
  - Congestion windows: `CONGESTION_WINDOWS = (7,14,21)`

- **`src/elo.py` via `EloConfig`**
  - `k` (default **20**), `hfa` (default **60**), `decay_factor_per_week` (default **0.995**),
    `offseason_shrink` (default **0.90**), `promoted_offset` (default **80**)

- **`src/train.py`**
  - `alpha` (blend weight; default **0.6**)
  - `calib_frac` (size of chronological calibration split; default **0.15**)

---

## Interpreting predictions

- **Fair odds**: `1 / p` (e.g., `p_A = 0.561` → fair odds ≈ `1.78`)
- **Expected value** at odds **O**: `EV = p * O − 1`
- **Kelly fraction**: `f = (pO − 1) / (O − 1)` (use ½-Kelly or ¼-Kelly in practice)

---

## Troubleshooting

- **“No CSVs found”** → check `--raw_dir` path.
- **Date parsing weirdness** → files use `dayfirst=True`; ensure `Date` is present and not mixed formats.
- **Team name mismatches** → extend `TEAM_ALIASES` in `features.py`.
- **Probabilities don’t sum to 1** → code renormalizes rows; if you modify, keep row-wise normalization.
- **Calibration warnings** → we use a custom Platt calibrator; if you switch to scikit’s calibrator on 1.6+, adopt their new API.

---

## Roadmap (optional next steps)

- Player availability & importance (minutes/xG/xA, injuries/suspensions)
- Market movement (opening→closing deltas)
- Per-team home-advantage learning
- Poisson/xG scoreline model + ensemble
- Automated EV/Kelly reporting in `predict.py` (input odds → EV table)

---

## Disclaimer

This project is for **educational and research** purposes. No model can guarantee profits. If you bet, do so responsibly.
