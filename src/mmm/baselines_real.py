"""Phase 3 holdout baselines on the same split as the MMM (train = all but the last n_holdout weeks).

Baselines: training mean, last training value, same week last year (t-52), OLS on competitor_sales_B
alone, OLS on all model columns (raw spend, controls, trend, yearly Fourier terms, no adstock or
saturation). OLS baselines use the ACTUAL holdout-week regressors, like the MMM holdout does.
"""
import numpy as np
import pandas as pd

from src.mmm import real_data as RD


def fourier_terms(dates: pd.Series, order: int = 2) -> pd.DataFrame:
    """sin/cos of 2*pi*k*dayofyear/365.25, k = 1..order."""
    t = pd.DatetimeIndex(dates).day_of_year.values / 365.25
    cols = {}
    for k in range(1, order + 1):
        cols[f"sin{k}"] = np.sin(2 * np.pi * k * t)
        cols[f"cos{k}"] = np.cos(2 * np.pi * k * t)
    return pd.DataFrame(cols)


def _metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    sse, sst = float(np.sum((y - yhat) ** 2)), float(np.sum((y - y.mean()) ** 2))
    return {"mape": float(np.mean(np.abs(y - yhat) / np.abs(y))), "r2": 1.0 - sse / sst}


def _ols_predict(A: np.ndarray, y: np.ndarray, n_tr: int) -> np.ndarray:
    A1 = np.column_stack([np.ones(len(A)), A])
    beta, *_ = np.linalg.lstsq(A1[:n_tr], y[:n_tr], rcond=None)
    return A1[n_tr:] @ beta


def holdout_baselines(raw: pd.DataFrame, n_holdout: int = RD.N_HOLDOUT, fourier_order: int = 2) -> dict:
    n = len(raw)
    n_tr = n - n_holdout
    y = raw[RD.TARGET].to_numpy(float)
    yh = y[n_tr:]
    X, _, _ = RD.prepare(raw, slice(0, n_tr))
    four = fourier_terms(raw["DATE"], fourier_order)
    cols = RD.CHANNELS + RD.CONTROLS
    A_all = np.column_stack([raw[RD.CHANNELS].to_numpy(float), X[RD.CONTROLS].to_numpy(float), four.to_numpy()])
    preds = {
        "training_mean": np.full(n_holdout, y[:n_tr].mean()),
        "last_value": np.full(n_holdout, y[n_tr - 1]),
        "same_week_last_year_t52": y[n_tr - 52:n - 52],
        "ols_competitor_sales_B_only": _ols_predict(raw[["competitor_sales_B"]].to_numpy(float), y, n_tr),
        "ols_all_model_columns": _ols_predict(A_all, y, n_tr),
    }
    out = {k: _metrics(yh, v) for k, v in preds.items()}
    out["ols_all_model_columns"]["columns"] = cols + list(four.columns)
    out["_holdout_cv"] = {"holdout": float(yh.std(ddof=1) / yh.mean()), "train": float(y[:n_tr].std(ddof=1) / y[:n_tr].mean())}
    return out
