# src/train.py
from __future__ import annotations
import argparse
import glob
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from joblib import dump

from features import load_matches, build_features
from draw_model import fit_calibrated_binary_model, predict_calibrated_binary, combine_two_stage


def _prepare_xy(feats: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Build X and multiclass y from feature table. Return X, y_int with mapping A->0, D->1, H->2.
    """
    feats = feats.dropna(subset=["target"]).reset_index(drop=True)
    X = feats.drop(columns=["target", "date", "home", "away"], errors="ignore").fillna(0.0)
    label_to_int = {"A": 0, "D": 1, "H": 2}
    y_int = feats["target"].map(label_to_int).astype(int).values
    return X, y_int


def _fit_two_stage_on_fold(X_tr: pd.DataFrame, y_tr: np.ndarray, calib_frac: float = 0.15, seed: int = 42):
    """
    Train calibrated draw model and calibrated conditional H|notD model on the training fold.
    Returns dict with 'draw' and 'cond' model dicts.
    """
    # Draw target (1 for D)
    y_draw = (y_tr == 1).astype(int)
    draw_obj = fit_calibrated_binary_model(X_tr, y_draw, calib_frac=calib_frac, random_state=seed)

    # Conditional target among non-draw rows: 1 if Home, 0 if Away
    mask_nd = (y_tr != 1)
    X_tr_nd = X_tr.iloc[mask_nd]
    y_win = (y_tr[mask_nd] == 2).astype(int)
    cond_obj = fit_calibrated_binary_model(X_tr_nd, y_win, calib_frac=calib_frac, random_state=seed)

    return {"draw": draw_obj, "cond": cond_obj}


def _predict_two_stage(models: dict, X: pd.DataFrame) -> np.ndarray:
    """
    Use fitted two-stage models to produce n x 3 matrix of probs in [A, D, H] order.
    """
    # p(D)
    pD = predict_calibrated_binary(models["draw"], X)
    # q(H|not D)
    qH = predict_calibrated_binary(models["cond"], X)
    # combine
    pA, pD, pH = combine_two_stage(pD, qH)
    return np.column_stack([pA, pD, pH])


def _fit_baseline_mc_on_fold(X_tr: pd.DataFrame, y_tr: np.ndarray, seed: int = 42):
    """
    Fit a baseline multiclass XGB (for optional blending / comparison).
    """
    clf = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=4,
        num_class=3,
    )
    pipe = Pipeline([
        ("scale", StandardScaler(with_mean=False)),
        ("clf", clf),
    ])
    pipe.fit(X_tr, y_tr)
    return pipe


def main(raw_dir: str, model_out: str):
    # ===== Load & features =====
    csvs = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    assert csvs, f"No CSVs found in {raw_dir}"

    matches = load_matches(csvs)

    # Try extras (preseason/cups) if present at ../extras
    extras_df = None
    extras_dir = os.path.join(os.path.dirname(raw_dir), "extras")
    if os.path.isdir(extras_dir):
        extra_csvs = sorted(glob.glob(os.path.join(extras_dir, "*.csv")))
        if extra_csvs:
            extras_df = pd.concat((pd.read_csv(p) for p in extra_csvs), ignore_index=True)

    try:
        feats = build_features(matches, extras=extras_df)
    except TypeError:
        feats = build_features(matches)

    X, y = _prepare_xy(feats)

    # ===== Walk-forward CV: compare two-stage vs blended with baseline multiclass =====
    tscv = TimeSeriesSplit(n_splits=5)
    logs_two, briers_two = [], []
    logs_blend, briers_blend = [], []

    alpha = 0.6  # blend weight on two-stage (tune 0.5–0.7)
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
        X_tr, y_tr = X.iloc[train_idx], y[train_idx]
        X_te, y_te = X.iloc[test_idx], y[test_idx]

        # Two-stage
        models_two = _fit_two_stage_on_fold(X_tr, y_tr, calib_frac=0.15, seed=42)
        proba_two = _predict_two_stage(models_two, X_te)

        # Baseline multiclass (optional blend)
        pipe_mc = _fit_baseline_mc_on_fold(X_tr, y_tr, seed=42)
        proba_mc = pipe_mc.predict_proba(X_te)  # [:, 0..2] in same class order as y

        # Blend
        proba_blend = np.clip(alpha * proba_two + (1 - alpha) * proba_mc, 0.0, 1.0)
        proba_blend /= proba_blend.sum(axis=1, keepdims=True)

        # Metrics
        y_onehot = np.zeros_like(proba_two)
        y_onehot[np.arange(len(y_te)), y_te] = 1.0

        logs_two.append(log_loss(y_te, proba_two, labels=[0, 1, 2]))
        briers_two.append(float(np.mean((proba_two - y_onehot) ** 2)))

        logs_blend.append(log_loss(y_te, proba_blend, labels=[0, 1, 2]))
        briers_blend.append(float(np.mean((proba_blend - y_onehot) ** 2)))

    print(f"CV Two-Stage    -> LogLoss: {np.mean(logs_two):.3f} | Brier: {np.mean(briers_two):.3f}")
    print(f"CV Two-Stage+MC -> LogLoss: {np.mean(logs_blend):.3f} | Brier: {np.mean(briers_blend):.3f} (alpha={alpha:.2f})")

    # ===== Fit final models on ALL data =====
    models_two = _fit_two_stage_on_fold(X, y, calib_frac=0.15, seed=42)
    pipe_mc = _fit_baseline_mc_on_fold(X, y, seed=42)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    dump({
        "two_stage": models_two,            # dict with calibrated binary models
        "baseline_mc": pipe_mc,             # Pipeline (StandardScaler + XGB)
        "blend_alpha": alpha,               # weight for two-stage in prediction
        "columns_master": list(X.columns),
        "label_order": ["A", "D", "H"],
        "feature_version": "elo+ewma+rest+sos+draw_two_stage_platt_v2"
    }, model_out)
    print(f"Saved model to {model_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw", help="directory with Football-Data CSVs")
    ap.add_argument("--model_out", default="models/pl_outcome_xgb.joblib")
    args = ap.parse_args()
    main(args.raw_dir, args.model_out)
