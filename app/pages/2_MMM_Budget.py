"""MMM budget: response curves, spend what-if slider, optimizer result, bounds sensitivity. No refit."""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data_loading as dl  # noqa: E402

st.title("MMM budget optimizer")
st.warning("SIMULATED data (Robyn example). Budget shifts are model-based what-ifs from observational data, not causal proof: "
           "validate with lift tests or geo experiments. Everything here assumes a steady state: the same spend every week, "
           "always on, which is extrapolated from bursty historical spend.")


@st.cache_data
def get_json():
    return dl.load_json(dl.BUDGET_JSON)


@st.cache_resource
def get_params():
    return dl.load_mmm_params()


try:
    bud = get_json()
    params, pchan = get_params()
except FileNotFoundError as e:
    st.error(f"{e}. Run the MMM pipeline first.")
    st.stop()
F = dl.run_facts(dl.load_json(dl.REAL_FIT_JSON), bud)
chs = bud["channels"]
if pchan != chs:
    st.error(f"Channel order mismatch between the saved posterior ({pchan}) and mmm_budget.json ({chs}). Rerun the MMM pipeline.")
    st.stop()
rc = bud["response_curves"]
bo = bud["budget_optimization"]

# ---- response curves -----------------------------------------------------------------------
st.header("Response curves")
st.caption(f"Steady-state weekly revenue contribution versus constant weekly spend. Line = posterior mean, band = {F['hdi']} interval. "
           "Spend beyond the observed weekly maximum is extrapolation (shaded, no data there).")
ch = st.selectbox("Channel", chs, format_func=dl.label)
df = dl.curve_frame(bud, ch)
lo_obs, hi_obs = rc["observed_weekly_spend_range"][ch]
cur = rc["current_avg_weekly_spend"][ch]
band = alt.Chart(df).mark_area(opacity=0.25).encode(x=alt.X("spend:Q", title="Weekly spend"), y=alt.Y("lo:Q", title="Weekly contribution"), y2="hi:Q")
line = alt.Chart(df).mark_line().encode(x="spend:Q", y="mean:Q")
extra = alt.Chart(pd.DataFrame({"x0": [hi_obs], "x1": [float(df["spend"].max())], "t": ["extrapolation"]})).mark_rect(opacity=0.12, color="red").encode(x="x0:Q", x2="x1:Q")
extra_txt = alt.Chart(pd.DataFrame({"x": [(hi_obs + float(df["spend"].max())) / 2], "t": ["extrapolation"]})).mark_text(dy=-5, color="red").encode(x="x:Q", text="t:N", y=alt.value(12))
cur_rule = alt.Chart(pd.DataFrame({"x": [cur], "t": ["current avg"]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
st.altair_chart(band + line + extra + extra_txt + cur_rule, width="stretch")
st.caption(f"Observed weekly spend range: {lo_obs:,.0f} to {hi_obs:,.0f}. Dashed line = current average weekly spend ({cur:,.0f}).")

# ---- slider --------------------------------------------------------------------------------
st.header("What-if: set weekly spend per channel")
cur_vec = np.array([rc["current_avg_weekly_spend"][c] for c in chs])
max_vec = np.array([rc["observed_weekly_spend_range"][c][1] for c in chs])
cols = st.columns(len(chs))
spend = []
for i, c in enumerate(chs):
    top = float(2 * max_vec[i])
    spend.append(cols[i].slider(dl.label(c), 0.0, top, float(cur_vec[i]), step=float(max(1, round(top / 200))), key=f"s_{c}"))
spend = np.array(spend)
pred = dl.predict_steady_state(spend, params)
base = dl.predict_steady_state(cur_vec, params)
lift = dl.spend_lift(spend, cur_vec, params)
a, b2, c2 = st.columns(3)
st.caption("Total weekly sales = baseline (trend, seasonality, controls) + media contribution. "
           "The slider output below is the media part only, in revenue units.")
a.metric("Predicted weekly media contribution (revenue units)", f"{pred['total']['mean']:,.0f}",
         help=f"{F['hdi']} interval [{pred['total']['hdi94'][0]:,.0f}, {pred['total']['hdi94'][1]:,.0f}]")
b2.metric("Current split held constant (revenue units)", f"{base['total']['mean']:,.0f}",
          help=f"{F['hdi']} interval [{base['total']['hdi94'][0]:,.0f}, {base['total']['hdi94'][1]:,.0f}]")
c2.metric("Difference vs current split (mean)", f"{lift['mean']:,.0f}")
st.write(f"Predicted weekly media contribution: {pred['total']['mean']:,.0f}, {F['hdi']} interval [{pred['total']['hdi94'][0]:,.0f}, {pred['total']['hdi94'][1]:,.0f}]. "
         f"Current split held constant: {base['total']['mean']:,.0f} [{base['total']['hdi94'][0]:,.0f}, {base['total']['hdi94'][1]:,.0f}]. "
         f"Difference: {lift['mean']:,.0f} [{lift['hdi94'][0]:,.0f}, {lift['hdi94'][1]:,.0f}]. "
         f"Total weekly spend: {spend.sum():,.0f} (current {cur_vec.sum():,.0f}).")
over = [dl.label(c) for i, c in enumerate(chs) if spend[i] > max_vec[i]]
if over:
    st.warning("Extrapolation: spend is above the observed weekly maximum for " + ", ".join(over) + ". No data support this region.")
st.caption(f"Steady state: the same spend every week for a long time (adstock fully built up). 'Current split held constant' is the model-implied "
           f"steady state at the current average spend, not the observed bursty series. The interval is the {F['hdi']} HDI over posterior draws "
           "and is conditional on the model.")

# ---- optimizer -----------------------------------------------------------------------------
st.header(f"Optimizer result (bounds {F['lo']}x to {F['hi']}x of current average spend)")
st.dataframe(dl.allocation_table(bud), hide_index=True, width="stretch")
ev = bo["evaluation_steady_state_weekly"]
lw, lp, lr = ev["lift_weekly_revenue"], ev["lift_pct_of_current_media_contribution"], ev["lift_pct_of_mean_weekly_total_revenue"]
st.markdown(
    f"- Total weekly budget fixed at {bo['weekly_total_budget']:,.0f}.\n"
    f"- Lift: {lw['mean']:,.0f} per week [{lw['hdi94'][0]:,.0f}, {lw['hdi94'][1]:,.0f}], steady state, optimized split held constant minus current split held constant.\n"
    f"- As % of media contribution: {100*lp['mean']:.1f}% [{100*lp['hdi94'][0]:.1f}, {100*lp['hdi94'][1]:.1f}]. "
    f"As % of total revenue: {100*lr['mean']:.1f}% [{100*lr['hdi94'][0]:.1f}, {100*lr['hdi94'][1]:.1f}].\n"
    f"- P(lift > 0): {lw['p_lift_positive_reported']} ({lw['n_draws_positive']} of {lw['n_draws']} draws).")
st.error(f"The allocation and the lift are bound-driven: {F['n_upper']} of {F['n_channels']} channels sit at their upper bound and "
         f"{', '.join(F['interior'])} (interior) takes the budget remainder. "
         f"{dl.lift_vs_cap_statement(bud, F['lo'])} "
         f"Read it only as the lift under the [{F['lo']}x, {F['hi']}x] guard-rail, never as the optimal lift.")

st.subheader("Bounds sensitivity")
st.dataframe(dl.sensitivity_table(bud), hide_index=True, width="stretch")
st.caption(f"Same optimizer, same total budget, different bounds. Lift is mean [{F['hdi']} HDI]. P(lift > 0) is conditional on the model and on "
           f"the same posterior that selected the allocation. {dl.widest_channel_statement(bud, F['hdi'])}")

with st.expander("All caveats saved with the results"):
    for c in bud["caveats"]:
        st.write("- " + c)
