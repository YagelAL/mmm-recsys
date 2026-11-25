"""Home page of the MMM + RecSys dashboard."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_loading as dl  # noqa: E402

st.set_page_config(page_title="MMM + RecSys", layout="wide")
st.title("Marketing Optimization: MMM + Recommender")
st.write(
    "This project has two parts. A Bayesian Marketing Mix Model estimates how much each "
    "channel contributes to sales and where to move budget. A recommender (BPR matrix "
    "factorization on Amazon Industrial and Scientific reviews, time-based split) is compared "
    "with popularity baselines. In production the MMM would set channel budgets and the "
    "recommender would personalize inside each channel."
)
st.page_link("pages/1_MMM_Overview.py", label="MMM overview: diagnostics, contributions, ROAS")
st.page_link("pages/2_MMM_Budget.py", label="MMM budget: response curves, spend what-if, optimizer")
st.page_link("pages/3_Recommender.py", label="Recommender: model comparison and user explorer")
st.info("All numbers on these pages are loaded from saved files in results/ (JSON, posterior .nc, parquet, CSV). "
        "Nothing is trained or refit when a page loads.")
try:
    mmm_licence, amazon_licence = dl.home_notes()
    st.caption(f"Data notes. The MMM data are SIMULATED (Meta Robyn example dataset, licence: {mmm_licence}), not real company sales, "
               "and MMM results are model-based estimates, not causal proof. "
               f"The recommender uses Amazon Reviews 2023 (McAuley Lab), licence: {amazon_licence}.")
except FileNotFoundError as e:
    st.error(f"{e}. Run the pipelines first.")
