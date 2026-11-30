import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_ui import get_predictor, setup, sidebar

setup("About", "ℹ️")
P = get_predictor()
sidebar(P, with_model=False)

st.title("About this project")
st.write("A machine learning course project (Topic 2). It predicts, at a chosen time before departure, whether a flight will leave the gate 15 or more minutes late.")


st.subheader("Data sources")
st.markdown("""
- **Flights:** US Department of Transportation, Bureau of Transportation Statistics, *Airline On-Time Performance Data*, 2015 (obtained through the Kaggle copy `aakashattuluri/ml-fddp-data`).
- **Weather:** Iowa Environmental Mesonet, ASOS/METAR archive, https://mesonet.agron.iastate.edu/request/download.phtml, downloaded 26 November 2026.
""")

st.subheader("The models behind this page")
meta = P.meta
rows = [{"Model": m["model"], "Checkpoint": m["checkpoint"], "Trained on": f"{m['train_rows']:,} flights",
         "Trained (UTC)": m["trained_utc"][:16], "Size (MB)": m["size_mb"]} for m in meta.get("models", {}).values()]
if rows:
    st.dataframe(rows, hide_index=True, width="stretch")
