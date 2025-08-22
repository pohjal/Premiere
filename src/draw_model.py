# src/draw_model.py
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def _make_binary_pipe(random_state: int = 42, n_jobs: int = 4, scale_pos_weight: float | None = None) -> Pipeline:
    """
    StandardScaler + XGB binary classifier that returns probabilities.
    scale_pos_weight balances positive/negative for imbalanced classes.
    """
    params = dict(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=n_jobs,
    )
    if scale_pos_weight is not None and np.isfinite(scale_pos_weight) and scale_pos_weight > 0:
        params["scale_pos_weight"] = float(scale_pos_weight)

    clf = XGBClassifier(**params)
    return Pipeline([
        ("scale", StandardScaler(with_mean=False)),
        ("clf", clf),
    ])


def _chronological_split(n: int, calib_frac: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """
    Split index [0..n-1] into train[:cut] and calibrate[cut:], preserving order.
    """
    cut = max(1, int(round(n * (1.0 - calib_frac))))
    cut = min(cut, n - 1)  # ensure at least 1 sample for calib
    train_idx = np.arange(0, cut, dtype=int)
    calib_idx = np.arange(cut, n, dtype=int)
    return train_idx, calib_idx


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def fit_calibrated_binary_model(
    X: pd.DataFrame,
    y: np.ndarray,
    calib_frac: float = 0.15,
    random_state: int = 42,
    n_jobs: int = 4,
) -> Dict[str, Any]:
    """
    Fit a binary pipeline and a Platt (sigmoid) calibration on a chronological holdout.
    Returns a dict with:
      - 'pipe': fitted Pipeline
      - 'platt_coef': float 'a' in sigmoid(a*logit(p) + b)
      - 'platt_intercept': float 'b'
      - 'columns': list of feature names (for alignment later)
    """
    n = len(X)
    if n < 40:
        calib_frac = 0.25  # more stable with small samples
    train_idx, calib_idx = _chronological_split(n, calib_frac=calib_frac)

    X_tr, y_tr = X.iloc[train_idx], y[train_idx]
    X_cal, y_cal = X.iloc[calib_idx], y[calib_idx]

    # Class imbalance handling
    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    spw = (neg / pos) if pos > 0 else 1.0

    pipe = _make_binary_pipe(random_state=random_state, n_jobs=n_jobs, scale_pos_weight=spw)
    pipe.fit(X_tr, y_tr)

    # Platt calibration on holdout: logistic regression of y on logit(p_raw)
    p_raw = pipe.predict_proba(X_cal)[:, 1]
    z = _logit(p_raw).reshape(-1, 1)

    lr = LogisticRegression(
        penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=random_state
    )
    lr.fit(z, y_cal)

    a = float(lr.coef_.ravel()[0])
    b = float(lr.intercept_.ravel()[0])

    return {
        "pipe": pipe,
        "platt_coef": a,
        "platt_intercept": b,
        "columns": list(X.columns),
    }


def predict_calibrated_binary(model: Dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """
    Predict calibrated probabilities for a binary calibrated model object produced by fit_calibrated_binary_model.
    """
    # Align columns
    cols = model["columns"]
    missing = [c for c in cols if c not in X.columns]
    if missing:
        X = pd.concat([X, pd.DataFrame(0.0, index=X.index, columns=missing)], axis=1)
    X = X[cols].fillna(0.0)

    p_raw = model["pipe"].predict_proba(X)[:, 1]
    z = _logit(p_raw)
    a = model["platt_coef"]
    b = model["platt_intercept"]
    p_cal = _sigmoid(a * z + b)
    return np.clip(p_cal, 0.0, 1.0)


def combine_two_stage(p_draw: np.ndarray, q_home_given_no_draw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Two-stage composition:
      pD = p_draw
      pH = (1 - pD) * q_home
      pA = 1 - pD - pH
    Returns (pA, pD, pH) aligned row-wise.
    """
    pD = np.asarray(p_draw, dtype=float).ravel()
    qH = np.asarray(q_home_given_no_draw, dtype=float).ravel()

    pD = np.clip(pD, 0.0, 1.0)
    qH = np.clip(qH, 0.0, 1.0)

    pH = (1.0 - pD) * qH
    pA = 1.0 - pD - pH

    M = np.column_stack([pA, pD, pH])

    # Normalize rows safely
    row_sums = M.sum(axis=1)
    good = row_sums > 0
    if np.any(good):
        M[good, :] = M[good, :] / row_sums[good, None]
    if np.any(~good):
        M[~good, :] = 1.0 / 3.0

    # Clip tiny negatives and renormalize
    M = np.clip(M, 0.0, 1.0)
    row_sums = M.sum(axis=1)
    M[row_sums > 0, :] /= row_sums[row_sums > 0, None]
    return M[:, 0], M[:, 1], M[:, 2]
