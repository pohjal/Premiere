# src/predict.py
from __future__ import annotations
import argparse
import os
import numpy as np
import pandas as pd
from joblib import load
from features import load_matches, build_features, prepare_fixtures
from draw_model import predict_calibrated_binary, combine_two_stage


def _align_to_cols(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Ensure X has exactly 'cols' (missing filled with 0, extra dropped)."""
    missing = [c for c in cols if c not in X.columns]
    if missing:
        X = pd.concat([X, pd.DataFrame(0.0, index=X.index, columns=missing)], axis=1)
    return X[cols].fillna(0.0)


def _two_stage_probs(two_stage_obj: dict, X: pd.DataFrame) -> np.ndarray:
    """
    Produce [A,D,H] probs using saved two-stage models (draw + conditional).
    Safe row-normalization (no shape errors).
    """
    pD = predict_calibrated_binary(two_stage_obj["draw"], X)  # shape (n,)
    qH = predict_calibrated_binary(two_stage_obj["cond"], X)  # shape (n,)

    pH = (1.0 - pD) * qH
    pA = 1.0 - pD - pH
    M = np.column_stack([pA, pD, pH])  # cols: [A, D, H]

    # Row-wise normalization (fix: use 1-D mask + [:, None] for broadcasting)
    row_sums = M.sum(axis=1)
    good = row_sums > 0
    if np.any(good):
        M[good, :] = M[good, :] / row_sums[good, None]
    if np.any(~good):
        M[~good, :] = 1.0 / 3.0

    # Final clip & renorm for safety
    M = np.clip(M, 0.0, 1.0)
    row_sums = M.sum(axis=1)
    M[row_sums > 0, :] /= row_sums[row_sums > 0, None]
    return M


def main(fixtures_csv: str, raw_dir: str, model_path: str, out_csv: str | None):
    # Load model pack
    pack = load(model_path)
    two_stage = pack["two_stage"]
    pipe_mc = pack["baseline_mc"]
    alpha = float(pack.get("blend_alpha", 0.6))
    cols_master = pack.get("columns_master", None)  # training feature order (for baseline_mc)

    # Build historical features from raw CSVs
    csvs = [os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.lower().endswith(".csv")]
    matches = load_matches(csvs)
    feats_hist = build_features(matches)  # same as training path

    # Prepare fixtures → rows with same engineered features
    fix_df = prepare_fixtures(fixtures_csv, feats_hist)
    if fix_df.empty:
        print("No fixtures could be prepared (maybe teams have no prior history?).")
        return

    X = fix_df.drop(columns=["date", "home", "away"], errors="ignore").fillna(0.0)

    # Two-stage probabilities (draw + conditional); draw_model handles its own column alignment
    proba_two = _two_stage_probs(two_stage, X)  # [A,D,H]

    # Baseline multiclass probabilities (align columns to training order)
    if cols_master is not None:
        X_mc = _align_to_cols(X.copy(), cols_master)
    else:
        X_mc = X
    proba_mc = pipe_mc.predict_proba(X_mc)  # assumed class order [0:A,1:D,2:H]

    # Blend (alpha toward two-stage)
    proba = np.clip(alpha * proba_two + (1.0 - alpha) * proba_mc, 0.0, 1.0)
    proba /= proba.sum(axis=1, keepdims=True)

    # Output
    out = pd.DataFrame({
        "date": fix_df["date"],
        "home": fix_df["home"],
        "away": fix_df["away"],
        "p_A": proba[:, 0],
        "p_D": proba[:, 1],
        "p_H": proba[:, 2],
    })
    labels = np.array(["A", "D", "H"])
    idx = proba.argmax(axis=1)
    out["pred"] = labels[idx]
    out["conf"] = proba.max(axis=1)

    with pd.option_context("display.max_rows", None, "display.max_columns", None):
        print(out.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        out.to_csv(out_csv, index=False)
        print(f"Saved predictions to {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures_csv", required=True, help="CSV with Date,HomeTeam,AwayTeam (or date,home,away)")
    ap.add_argument("--raw_dir", default="data/raw", help="Directory with Football-Data CSVs")
    ap.add_argument("--model_path", default="models/pl_outcome_xgb.joblib", help="Trained two-stage model path")
    ap.add_argument("--out_csv", default=None, help="Optional path to save predictions CSV")
    args = ap.parse_args()
    main(args.fixtures_csv, args.raw_dir, args.model_path, args.out_csv)
