import os
import sys
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_ui import get_predictor, load_test_predictions, pct, setup, sidebar
from predictor import CHECKPOINT_LABEL, MODEL_LABEL

setup("Explore flights", "🔎")
P = get_predictor()
ck, _ = sidebar(P, with_model=False)
d = load_test_predictions(ck)
models = [c[len("p_late_"):] for c in d.columns if c.startswith("p_late_") and c != "p_late_majority"]
info = P.meta["checkpoints"][ck]

st.title("Explore the test flights")
st.write(f"The {len(d):,} flights from **8 to 31 December 2015** that no model saw during training or tuning, scored **{CHECKPOINT_LABEL[ck]}**. "
         "Each model's probability is the average of its three training seeds (the final test run). Filter the flights and see how a model did on them.")

c1, c2, c3, c4 = st.columns(4)
days = c1.date_input("Dates", (date(2015, 12, 8), date(2015, 12, 31)), min_value=date(2015, 12, 8), max_value=date(2015, 12, 31))
airline = c2.selectbox("Airline", ["All"] + sorted(d.AIRLINE.dropna().unique()))
origin = c3.selectbox("Departing from", ["All"] + sorted(d.ORIGIN_AIRPORT.dropna().unique()))
outcome = c4.selectbox("What happened", ["All", "Late", "On time"])
c1, c2 = st.columns(2)
model = c1.selectbox("Model", models, index=models.index("lightgbm") if "lightgbm" in models else 0, format_func=lambda m: MODEL_LABEL.get(m, m))
thr = c2.slider("Decision threshold", 0.05, 0.95, float(info["best_f1_threshold"]), 0.01)

lo, hi = (days[0], days[1]) if isinstance(days, (tuple, list)) and len(days) == 2 else (days[0] if isinstance(days, (tuple, list)) else days,) * 2
m = (d.sched_dep_utc.dt.date >= lo) & (d.sched_dep_utc.dt.date <= hi)
if airline != "All":
    m &= d.AIRLINE == airline
if origin != "All":
    m &= d.ORIGIN_AIRPORT == origin
if outcome != "All":
    m &= d.actual_late == (1 if outcome == "Late" else 0)
s = d[m]
if s.empty:
    st.warning("No flights match these filters.")
    st.stop()

p, y = s[f"p_late_{model}"].to_numpy(), s.actual_late.to_numpy()
flag = p >= thr
tp, fp, fn, tn = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum()), int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
a, b, c, e, f = st.columns(5)
a.metric("Flights", f"{len(s):,}")
b.metric("Actually late", pct(y.mean()))
c.metric("Model's average estimate", pct(p.mean()), help="If the model is well calibrated this is close to the actual late rate.")
e.metric("Precision", pct(tp / max(tp + fp, 1)) if tp + fp else "n/a", help="Of the flights flagged as late, how many really were.")
f.metric("Recall", pct(tp / max(tp + fn, 1)) if tp + fn else "n/a", help="Of the flights that were late, how many were flagged.")
if len(np.unique(y)) == 2:
    st.caption(f"ROC-AUC on these flights: {roc_auc_score(y, p):.3f} (0.5 = guessing, 1 = perfect ranking).")
st.write("**Flagged late vs what happened**")
st.dataframe(pd.DataFrame({"Really late": [tp, fn], "Really on time": [fp, tn]}, index=["Flagged as late", "Not flagged"]), width="stretch")

show = s[["sched_dep_utc", "AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "actual_late", f"p_late_{model}"]].rename(
    columns={"sched_dep_utc": "Departure (UTC)", "AIRLINE": "Airline", "ORIGIN_AIRPORT": "From", "DESTINATION_AIRPORT": "To",
             "actual_late": "Actually late", f"p_late_{model}": "Chance of late"})
show["Flagged"] = flag[: len(show)]
st.dataframe(show.head(1000), width="stretch", hide_index=True,
             column_config={"Chance of late": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
st.caption("Showing at most the first 1,000 matching flights. The download has all of them.")
st.download_button("Download the matching flights as CSV", s.to_csv(index=False).encode(), file_name=f"flights_{ck}_{model}.csv", mime="text/csv")
