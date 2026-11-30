import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_ui import BLUE, GREEN, ORANGE, RED, get_predictor, load_csv, setup, sidebar

setup("Data and method", "📚")
P = get_predictor()
sidebar(P, with_model=False)

st.title("The data and the method")
st.subheader("The checkpoint rule")
st.write("A prediction made at time T may use the published schedule, static facts (airline, route, distance) and anything already observed at or before T. "
         "It may not use anything about the flight's own departure, taxi, arrival or delay causes, and no statistic computed from data after T or from the test period.")

st.subheader("How time is split")
fig = go.Figure()
spans = [("Training (growing)", "2015-01-01", "2015-12-06", BLUE), ("Gap day", "2015-12-06", "2015-12-08", ORANGE), ("Final test", "2015-12-08", "2016-01-01", RED)]
for label, a, b, col in spans:
    fig.add_trace(go.Bar(y=["Development / test"], x=[(pd.Timestamp(b) - pd.Timestamp(a)).days], base=[(pd.Timestamp(a) - pd.Timestamp("2015-01-01")).days],
                         orientation="h", name=label, marker_color=col))
for i, m in enumerate(["Jun (tuning)", "Jul", "Aug", "Sep", "Oct", "Nov"]):
    starts = [151, 181, 212, 243, 273, 304]
    ends = [181, 212, 243, 273, 304, 334]
    fig.add_trace(go.Bar(y=["Validation months"], x=[ends[i] - starts[i]], base=[starts[i]], orientation="h", name=m, marker_color="#9f7aea" if i == 0 else GREEN))
fig.update_layout(barmode="overlay", height=260, xaxis_title="day of 2015", showlegend=True, margin=dict(t=10))
st.plotly_chart(fig, width="stretch")
st.caption("Each validation month trains on every flight before it (minus one day). June is used only to tune settings. "
           "The test flights (8 to 31 December) were scored once, at the very end.")

st.subheader("How the models are judged")
st.markdown("""
- **ROC-AUC**: the chance that a randomly chosen late flight gets a higher score than a randomly chosen on-time flight. 0.5 is guessing, 1.0 is perfect.
- **PR-AUC**: the balance between precision (flagged flights that are really late) and recall (late flights that get flagged). Its baseline is the late rate, so it is not comparable between months.
- **PR-lift**: PR-AUC divided by the late rate. A useless model scores 1. This makes months and the test period comparable.
- **Brier score**: how far the predicted probabilities are from what happened (lower is better).
- **Precision, recall, F1** at a chosen threshold.
""")

st.subheader("Every column and why it is allowed or not")
a = load_csv("column_audit.csv")
if a is not None:
    role = st.radio("Show", ["All columns", "Only the 25 features (inputs)", "Excluded columns"], horizontal=True)
    if role.startswith("Only"):
        a = a[a.role == "input"]
    elif role.startswith("Excluded"):
        a = a[a.role != "input"]
    st.dataframe(a.rename(columns={"column": "Column", "type": "Type", "justification": "Why", "role": "Role"}), hide_index=True, width="stretch")

st.subheader("Limits to keep in mind")
st.markdown("""
- One year of data (2015) and the 25 busiest origin airports. Other years or airports may behave differently.
- The test period, December, is unusual (holiday travel, winter weather) and has a higher late rate than any validation month.
- No crew, maintenance, air-traffic-control or live weather feed was available. Weather comes from one station per airport and can be up to three hours old.
- The what-if mode lets you type any values, but combinations far from the 2015 data give unreliable answers.
""")
