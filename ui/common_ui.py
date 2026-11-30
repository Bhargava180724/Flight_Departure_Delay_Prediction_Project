"""Shared helpers for every screen: page set-up, cached loaders, the checkpoint/model selectors, and plain-language text."""
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

UI_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(UI_DIR)
sys.path.insert(0, UI_DIR)

from predictor import CHECKPOINT_LABEL, MODEL_LABEL, Predictor  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
BLUE, ORANGE, RED, GREEN, GREY = "#2b6cb0", "#ed8936", "#c53030", "#2f855a", "#718096"


def setup(title, icon="✈️"):
    st.set_page_config(page_title=f"{title} | Flight delay predictor", page_icon=icon, layout="wide")
    st.markdown(
        "<style>.block-container{padding-top:2rem;} div[data-testid='stMetricValue']{font-size:1.6rem;}"
        ".note{color:#4a5568;font-size:0.9rem;}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_predictor():
    return Predictor()


@st.cache_data(show_spinner=False)
def load_csv(rel_path, **kw):
    path = os.path.join(ROOT, rel_path)
    return pd.read_csv(path, **kw) if os.path.exists(path) else None


@st.cache_data(show_spinner=False)
def load_test_flights(ck):
    t = pd.read_parquet(os.path.join(ROOT, "ui_models", f"test_flights_{ck}.parquet"))
    t["sched_dep_utc"] = pd.to_datetime(t["sched_dep_utc"], utc=True)
    return t


@st.cache_data(show_spinner=False)
def load_test_predictions(ck):
    d = pd.read_csv(os.path.join(RESULTS, "final", f"test_predictions_{ck}.csv"))
    d["sched_dep_utc"] = pd.to_datetime(d["sched_dep_utc"], utc=True)
    return d


def sidebar(P, with_model=True):
    """Checkpoint and model selectors that stay the same on every screen (kept in session state)."""
    st.sidebar.title("✈️ Flight delay predictor")
    st.sidebar.caption("Will a flight leave the gate 15 or more minutes late?")
    ck = st.sidebar.radio("When is the prediction made?", ["T30", "T360"], key="ck",
                          format_func=lambda c: CHECKPOINT_LABEL[c].capitalize())
    name = None
    if with_model:
        models = P.available(ck)
        if not models:
            st.sidebar.error("No trained models found. Run `python train_ui_models.py` first.")
            st.stop()
        if st.session_state.get("model") not in models:
            st.session_state["model"] = models[0]
        name = st.sidebar.selectbox("Model", models, key="model", format_func=lambda m: MODEL_LABEL[m])
    st.sidebar.divider()
    st.sidebar.caption("Course project on 2015 US flight data. An estimate from past patterns, not a guarantee.")
    return ck, name


def risk_band(p, base_rate, threshold):
    if p >= threshold:
        return "HIGH RISK", RED
    if p >= base_rate:
        return "ELEVATED", ORANGE
    return "LOW RISK", GREEN


def show_image(rel_path, caption=None):
    path = os.path.join(ROOT, rel_path)
    if os.path.exists(path):
        st.image(path, caption=caption, width="stretch")
    else:
        st.info(f"Not available yet: `{rel_path}`")


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"
