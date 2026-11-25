"""Run each Streamlit page script headlessly with AppTest; assert no exceptions."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app"
PAGES = ["streamlit_app.py", "pages/1_MMM_Overview.py", "pages/2_MMM_Budget.py", "pages/3_Recommender.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(str(APP / page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_recommender_content():
    at = AppTest.from_file(str(APP / "pages/3_Recommender.py"), default_timeout=60).run()
    assert len(at.dataframe) >= 4
    assert at.selectbox[0].value


# ---- Phase 8b: MMM pages -------------------------------------------------------------------
import sys  # noqa: E402

import pytest  # noqa: E402,F811

sys.path.insert(0, str(APP))
import data_loading as dl  # noqa: E402


def test_mmm_overview_content():
    at = AppTest.from_file(str(APP / "pages/1_MMM_Overview.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.dataframe) == 4
    assert any("SIMULATED" in w.value for w in at.warning)


def test_mmm_budget_content_and_slider_default():
    at = AppTest.from_file(str(APP / "pages/2_MMM_Budget.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.slider) == 5 and len(at.dataframe) == 2
    cur = dl.load_json(dl.BUDGET_JSON)["response_curves"]["current_avg_weekly_spend"]
    for s, c in zip(at.slider, cur):  # default = rounded current avg
        assert s.value == pytest.approx(cur[c], abs=0.5)
    at.slider[0].set_value(at.slider[0].max).run()  # beyond observed max -> extrapolation warning, no exception
    assert not at.exception
    assert any("Extrapolation" in w.value for w in at.warning)


def test_slider_at_current_split_equals_json():
    b = dl.load_json(dl.BUDGET_JSON)
    params, chans = dl.load_mmm_params()
    assert chans == b["channels"]
    cur = [b["response_curves"]["current_avg_weekly_spend"][c] for c in chans]
    ref = b["budget_optimization"]["evaluation_steady_state_weekly"]["current_split_held_constant_weekly_contribution"]
    pred = dl.predict_steady_state(cur, params)["total"]
    assert pred["mean"] == pytest.approx(ref["mean"], rel=1e-6)
    assert pred["hdi94"] == pytest.approx(ref["hdi94"], rel=1e-6)
    # optimizer allocation reproduces the saved lift
    opt = [b["budget_optimization"]["optimized_allocation_weekly"][c] for c in chans]
    lift = dl.spend_lift(opt, cur, params)
    sv = b["budget_optimization"]["evaluation_steady_state_weekly"]["lift_weekly_revenue"]
    assert lift["mean"] == pytest.approx(sv["mean"], rel=1e-6)
    assert lift["hdi94"] == pytest.approx(sv["hdi94"], rel=1e-6)


def test_mmm_tables():
    b = dl.load_json(dl.BUDGET_JSON)
    f = dl.load_json(dl.REAL_FIT_JSON)
    assert len(dl.sensitivity_table(b)) == 6 and len(dl.roas_table(b)) == 5 and len(dl.contribution_table(b)) == 5
    assert "> 0.999 (model-conditional)" in set(dl.sensitivity_table(b)["P(lift > 0)"])
    assert list(dl.diagnostics_table(f)["divergences"]) == [0, 0]
    assert dl.holdout_table(f).iloc[1]["MAPE"] < dl.holdout_table(f).iloc[0]["MAPE"]  # OLS beats MMM
    cf = dl.curve_frame(b, "tv_S")
    assert cf["extrapolation"].any() and not cf["extrapolation"].all()


# ---- Phase 8 fix round 1 -------------------------------------------------------------------
def test_slider_defaults_exact_and_zero_difference_at_load():
    at = AppTest.from_file(str(APP / "pages/2_MMM_Budget.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    cur = dl.load_json(dl.BUDGET_JSON)["response_curves"]["current_avg_weekly_spend"]
    for s, c in zip(at.slider, cur):
        assert s.value == cur[c]  # unrounded, exact
    diff = [m for m in at.metric if m.label.startswith("Difference")][0]
    assert diff.value == "0"
    assert any("Difference: 0 [0, 0]" in m.value for m in at.markdown)
    assert any("revenue units" in m.label for m in at.metric)


def test_run_facts_from_json():
    fit, b = dl.load_json(dl.REAL_FIT_JSON), dl.load_json(dl.BUDGET_JSON)
    F = dl.run_facts(fit, b)
    assert (F["lo"], F["hi"]) == (0.5, 1.5) and F["n_upper"] == 4 and F["interior"] == ["Out-of-home"]
    assert F["weeks"] == 208 and F["holdout_weeks"] == 12 and F["hdi"] == "94%"
    assert "roughly linearly" not in " ".join(b["caveats"])
    ct = dl.contribution_over_time_frame(b)
    assert len(ct) == 5 * len(b["contribution_over_time"]["dates"])


def test_home_and_overview_notes():
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception and any("SIMULATED" in c.value and "Amazon" in c.value for c in at.caption)
    at = AppTest.from_file(str(APP / "pages/1_MMM_Overview.py"), default_timeout=60).run()
    assert not at.exception
