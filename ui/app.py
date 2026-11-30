import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_ui import get_predictor, load_csv, pct, setup, sidebar

setup("Home")
P = get_predictor()
ck, _ = sidebar(P, with_model=False)

st.title("Flight Departure Delay Predictor")
st.subheader("Will this flight leave the gate 15 or more minutes late?")
st.write("Pick a moment, 30 minutes or 6 hours before departure, and the system estimates the chance of a late departure from the schedule, "
         "the aircraft's previous flight, how busy the airport is, and the weather. Ten models were built and compared on 3.3 million flights from 2015, "
         "then tested once on the last 24 days of December.")

st.markdown("##### Headline results (final test, December 8-31)")
cols = st.columns(4)
for col, c, lab in zip(cols[:2], ("T30", "T360"), ("30 minutes ahead", "6 hours ahead")):
    t = load_csv(f"results/final/test_{c}.csv")
    if t is not None:
        best = t.sort_values("roc_auc", ascending=False).iloc[0]
        col.metric(f"Best model, {lab}", f"ROC-AUC {best.roc_auc:.3f}", help=f"{best.model}; 95% interval {best.roc_auc_ci_low:.3f} to {best.roc_auc_ci_high:.3f}")
t = load_csv("results/final/test_T30.csv")
if t is not None:
    cols[2].metric("Test flights", f"{int(t.n_test.iloc[0]):,}", help="Flights from 8 to 31 December 2015, never used for training or tuning")
    cols[3].metric("Models compared", f"{len(t)}", help="Including a majority-class baseline and PCA vs no-PCA")

st.divider()
a, b, c = st.columns(3)
with a:
    st.markdown("#### Predict a flight")
    st.write("Replay a real December flight or describe your own, and see the chance of a late departure and why.")
    st.page_link("pages/1_Predict.py", label="Open", icon="✈️")
with b:
    st.markdown("#### Explore the test flights")
    st.write("Filter the 230,000 test flights by day, airline or airport and see how well a model did.")
    st.page_link("pages/2_Explore_flights.py", label="Open", icon="🔎")
with c:
    st.markdown("#### Compare the models")
    st.write("Accuracy, tuning gains, speed and size of all ten models.")
    st.page_link("pages/3_Compare_models.py", label="Open", icon="📊")
a, b, c = st.columns(3)
with a:
    st.markdown("#### What the analyses show")
    st.write("Which information matters, where models fail, and whether the probabilities can be trusted.")
    st.page_link("pages/4_Analysis.py", label="Open", icon="🧪")
with b:
    st.markdown("#### The data and the method")
    st.write("The checkpoint rule, how time is split, the metrics, and the full column audit.")
    st.page_link("pages/5_Data_and_method.py", label="Open", icon="📚")
with c:
    st.markdown("#### About")
    st.write("Team, data sources, and the models behind this page.")
    st.page_link("pages/6_About.py", label="Open", icon="ℹ️")

st.divider()
st.caption("Why is the longer horizon harder? Half an hour before departure the aircraft's previous flight has often landed, and that is the strongest warning sign. "
           "Six hours ahead it has usually not landed yet, so the model has far less to go on.")
