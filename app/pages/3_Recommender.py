"""Recommender page: model comparison tables and per-user explorer. Read-only, no training."""
import random
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data_loading as dl  # noqa: E402

st.title("Recommender: BPR-MF vs popularity")


@st.cache_data
def get_metrics():
    return dl.load_json(dl.METRICS_JSON)


@st.cache_data
def get_user_data():
    return dl.load_user_data()


# ---- 1. model comparison -------------------------------------------------------------------
st.header("Model comparison")
try:
    metrics = get_metrics()
except FileNotFoundError as e:
    st.error(f"{e}. Run the recsys pipeline first.")
    metrics = None

if metrics:
    protos = metrics["protocols"]
    final = protos[dl.FINAL]
    st.subheader(final["label"])
    st.dataframe(dl.model_table(final), hide_index=True, width="stretch")
    st.caption(dl.ci_method(metrics) + " Coverage@10 is a catalog-level point value. "
               "n is the number of evaluated users (column 'n users').")

    st.caption(dl.recsys_caption(metrics))
    with st.expander("Paired differences, BPR-MF (seed 0) minus baseline (final window)"):
        st.dataframe(dl.paired_table(final), hide_index=True, width="stretch")
        seeds = dl.paired_seeds_table(final)
        if not seeds.empty:
            st.write("Same, for BPR seeds 1 and 2:")
            st.dataframe(seeds, hide_index=True, width="stretch")
    with st.expander("RecentlyPopular window (W) sensitivity (final window)"):
        st.dataframe(dl.w_sensitivity_table(final), hide_index=True, width="stretch")
        st.caption(f"W={metrics['recently_popular_W_days']} days was chosen on validation; this table is a sensitivity check, not a selection.")
    with st.expander("BPR-MF seed spread (final window)"):
        st.dataframe(dl.seed_table(final), hide_index=True, width="stretch")
    for key in ("validation_train_to_val", "secondary_train_to_test"):
        if key in protos:
            with st.expander(protos[key]["label"]):
                st.dataframe(dl.model_table(protos[key]), hide_index=True, width="stretch")
                st.dataframe(dl.paired_table(protos[key]), hide_index=True, width="stretch")
                st.dataframe(dl.w_sensitivity_table(protos[key]), hide_index=True, width="stretch")

# ---- 2. user explorer ----------------------------------------------------------------------
st.header("User explorer (final test window)")
st.caption("Item ids are Amazon parent_asin strings; no item titles are available in the data.")
try:
    data = get_user_data()
except FileNotFoundError as e:
    st.error(f"{e}. User explorer unavailable.")
    st.stop()

users = dl.final_users(data)
if "pick" not in st.session_state:
    st.session_state.pick = random.Random(0).choice(list(users["user_id"]))  # fixed default
c1, c2 = st.columns([3, 1])
query = c1.text_input("Search user_id (substring)", "")
if c2.button("Random user"):
    st.session_state.pick = random.choice(list(users["user_id"]))
matches = dl.find_users(users, query)
st.caption(f"{len(matches)} of {len(users)} users match")
options = list(matches["user_id"].head(500))
if st.session_state.pick in list(users["user_id"]) and st.session_state.pick not in options:
    options.insert(0, st.session_state.pick)
if not options:
    st.warning("No user matches the search.")
    st.stop()
uid = st.selectbox("User", options, index=options.index(st.session_state.pick)
                   if st.session_state.pick in options else 0)
user = int(users.loc[users["user_id"] == uid, "user"].iloc[0])

test_items = dl.user_test_items(data, user)
hist = dl.user_history(data, user)
st.subheader(f"Trainval history ({len(hist)} items)")
st.dataframe(hist, hide_index=True, width="stretch")
st.write(f"Test-final items for this user ({len(test_items)}): " + ", ".join(sorted(test_items)))
a, b = st.columns(2)
with a:
    st.subheader("BPR-MF top-10")
    st.dataframe(dl.mark_hits(dl.bpr_top10(data, user), test_items), hide_index=True)
with b:
    st.subheader("MostPopular top-10")
    st.dataframe(dl.mark_hits(dl.popular_top10(data, user), test_items), hide_index=True)
