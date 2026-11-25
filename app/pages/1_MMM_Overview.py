"""MMM overview: diagnostics, holdout, contribution share, ROAS. Reads saved JSON only, no refit."""
import sys
from pathlib import Path

import altair as alt
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data_loading as dl  # noqa: E402

st.title("MMM overview")


@st.cache_data
def get_json():
    return dl.load_json(dl.REAL_FIT_JSON), dl.load_json(dl.BUDGET_JSON)


try:
    fit, bud = get_json()
except FileNotFoundError as e:
    st.error(f"{e}. Run the MMM pipeline first.")
    st.stop()

F = dl.run_facts(fit, bud)
st.warning(f"The data are SIMULATED, not real company sales: {F['source']}, {F['weeks']} weeks, {F['n_channels']} spend channels. "
           "Everything below is model-based, not causal proof.")

st.header("Diagnostics")
st.dataframe(dl.diagnostics_table(fit), hide_index=True, width="stretch")
st.caption(f"{F['chains']} chains, {F['draws']} draws each ({F['total_draws']} draws), {F['tune']} tuning steps, "
           f"target_accept {F['target_accept']}, seed {F['seed']}. {F['hdi']} intervals (HDI) are used throughout. "
           f"Convergence gate passed: {dl.yes_no(fit['gate_passed'])} (R-hat, divergences and ESS, see table).")

st.header(f"Holdout accuracy (last {F['holdout_weeks']} weeks)")
st.dataframe(dl.holdout_table(fit), hide_index=True, width="stretch")
st.caption(dl.holdout_statement(fit) + " The MMM is used for its channel decomposition and uncertainty, "
           "not for forecasting. Holdout accuracy does not validate the channel split. "
           "The holdout weeks use the actual future values of the controls and are low-variance.")

st.header("Contribution share per channel")
st.dataframe(dl.contribution_table(bud), hide_index=True, width="stretch")
st.caption(f"Mean [{F['hdi']} HDI]. Share of media contribution = channel's part of all media-driven revenue over the {F['weeks']} weeks. "
           f"Widest intervals (weakest identified): {' and '.join(F['widest'])}. Lowest lower edge: {F['low_edge_channel']} at "
           f"{100 * F['low_edge']:.1f}%; an edge near 0 means the data cannot rule out zero.")

st.subheader("Channel contribution over time")
ct = dl.contribution_over_time_frame(bud)
st.altair_chart(alt.Chart(ct).mark_area().encode(
    x=alt.X("date:T", title="Week"), y=alt.Y("contribution:Q", title="Weekly media contribution (revenue units)"),
    color=alt.Color("Channel:N"), tooltip=["date:T", "Channel:N", alt.Tooltip("contribution:Q", format=",.0f")]),
    width="stretch")
st.caption("Posterior-mean weekly contribution per channel, stacked (saved in the budget results, no refit). "
           + dl.spend_burstiness_statement(bud))

st.header("ROAS: three different quantities")
st.dataframe(dl.roas_table(bud), hide_index=True, width="stretch")
st.markdown(
    f"- **Historical average ROAS**: revenue attributed to the channel over the {F['weeks']} weeks divided by its total spend, using the actual bursty spend.\n"
    "- **Steady-state average ROAS**: weekly revenue if the average weekly spend were held constant every week, divided by that spend.\n"
    "- **Marginal ROAS**: extra weekly revenue per extra unit of weekly spend, at the current average spend.")
below = [c for c in bud["channels"] if bud["roas_marginal_at_avg_weekly_spend"][c]["mean"] < bud["roas_steady_state_average_at_avg_weekly_spend"][c]["mean"]]
st.caption("Compare marginal ROAS only with the steady-state average (same basis); marginal is below it for "
           f"{'every channel' if len(below) == len(bud['channels']) else str(len(below)) + ' of ' + str(len(bud['channels'])) + ' channels'}. "
           f"Historical average uses bursty spend (zero in many weeks) and is not comparable with marginal ROAS. Mean [{F['hdi']} HDI].")
