"""Fast checks for Phase 3 (Robyn simulated data): data prep, holdout split, metric functions."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mmm import fit_real as FR  # noqa: E402
from src.mmm import real_data as RD  # noqa: E402


def test_prepare_events_scaling_no_nan():
    raw = RD.load_raw()
    X, y, sc = RD.prepare(raw)
    assert len(X) == 208 and X.drop(columns="date").notna().all().all() and y.notna().all()
    assert X["event1"].sum() == 1 and X["event2"].sum() == 1
    assert set(np.unique(X[["event1", "event2"]].values)) == {0.0, 1.0}
    assert X.loc[raw["events"] == "event1", "event1"].iloc[0] == 1
    for c in RD.SCALED_CONTROLS:
        assert X[c].abs().max() == pytest.approx(1.0)
    assert X["trend"].min() == 0 and X["trend"].max() == 1
    assert "facebook_I" not in X.columns and "search_clicks_P" not in X.columns
    assert list(X.columns) == ["date"] + RD.CHANNELS + RD.CONTROLS
    assert FR.check_controls(X) <= 1.0


def test_scaling_uses_training_rows_only():
    raw = RD.load_raw()
    X, _, sc = RD.prepare(raw, slice(0, 196))
    assert sc["competitor_sales_B"] == raw["competitor_sales_B"].iloc[:196].max()
    assert X["trend"].iloc[195] == pytest.approx(195 / 207)


def test_unknown_event_label_rejected():
    raw = RD.load_raw().copy()
    raw.loc[0, "events"] = "event9"
    with pytest.raises(ValueError):
        RD.prepare(raw)


def test_holdout_split_dates():
    X, y, _ = RD.prepare(RD.load_raw())
    Xtr, ytr, Xho, yho = RD.split_holdout(X, y)
    assert len(Xtr) == 196 and len(Xho) == 12 and len(ytr) == 196 and len(yho) == 12
    assert str(Xtr.date.iloc[-1].date()) == "2019-08-19"
    assert str(Xho.date.iloc[0].date()) == "2019-08-26" and str(Xho.date.iloc[-1].date()) == "2019-11-11"
    assert Xtr.date.max() < Xho.date.min()


def test_metrics_and_coverage():
    y = np.array([100.0, 200.0, 300.0])
    m = FR.metrics(y, y)
    assert m["mape"] == 0 and m["r2"] == 1.0 and m["rmse"] == 0
    m = FR.metrics(y, np.array([110.0, 180.0, 330.0]))
    assert m["mape"] == pytest.approx((0.1 + 0.1 + 0.1) / 3)
    assert m["r2"] == pytest.approx(1 - (100 + 400 + 900) / 20000)
    assert FR.metrics(y, np.full(3, y.mean()))["r2"] == pytest.approx(0.0)
    draws = np.tile(np.arange(100.0), (3, 1))
    assert FR.coverage(np.array([50.0, 50.0, 200.0]), draws) == pytest.approx(2 / 3)


def test_real_model_builds():
    X, y, _ = RD.prepare(RD.load_raw())
    mmm = FR.build_mmm_real()
    mmm.build_model(X, y)
    assert {"adstock_alpha", "gamma_control", "y_sigma"} <= {v.name for v in mmm.model.free_RVs}


def test_holdout_baselines():
    from src.mmm import baselines_real as BR
    raw = RD.load_raw()
    b = BR.holdout_baselines(raw)
    n_tr = len(raw) - 12
    y = raw["revenue"].to_numpy()
    assert b["training_mean"]["mape"] == pytest.approx(np.mean(np.abs(y[n_tr:] - y[:n_tr].mean()) / y[n_tr:]))
    assert b["last_value"]["mape"] == pytest.approx(np.mean(np.abs(y[n_tr:] - y[n_tr - 1]) / y[n_tr:]))
    assert b["same_week_last_year_t52"]["mape"] == pytest.approx(np.mean(np.abs(y[n_tr:] - y[n_tr - 52:208 - 52]) / y[n_tr:]))
    assert 0 < b["ols_all_model_columns"]["mape"] < b["training_mean"]["mape"]
    assert len(b["ols_all_model_columns"]["columns"]) == 5 + 5 + 4


def test_ols_baseline_recovers_exact_linear():
    import pandas as pd
    from src.mmm import baselines_real as BR
    x = np.arange(60.0)
    A = x[:, None]
    y = 3 + 2 * x
    p = BR._ols_predict(A, y, 48)
    assert np.allclose(p, y[48:])
    f = BR.fourier_terms(pd.Series(pd.date_range("2020-01-06", periods=5, freq="W-MON")))
    assert list(f.columns) == ["sin1", "cos1", "sin2", "cos2"] and f.shape == (5, 4)
