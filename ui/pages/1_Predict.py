import os
import sys
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_ui import (BLUE, GREY, ORANGE, RED, GREEN, get_predictor, load_csv, load_test_flights, load_test_predictions, pct,
                       risk_band, setup, sidebar)
from predictor import CHECKPOINT_LABEL, EXPLAINABLE, FEATURES, MODEL_LABEL, PLAIN

setup("Predict a flight")
P = get_predictor()
ck, name = sidebar(P)
info = P.meta["checkpoints"][ck]
base_rate, best_thr = info["dev_late_rate"], info["best_f1_threshold"]

st.title("Predict a flight")
st.write(f"How likely is a flight to leave the gate **15 or more minutes late**, judged **{CHECKPOINT_LABEL[ck]}**? "
         "Choose a real December flight to see how the model did, or describe a flight of your own.")

mode = st.radio("What do you want to do?", ["Replay a real December flight", "Try your own flight (what-if)"], horizontal=True)


def thresholds_table():
    return load_csv(f"results/analysis/threshold_{ck}.csv")


def score_row(name_, ck_, X):
    return float(P.predict(ck_, name_, X)[0])


def show_result(X, actual=None, saved=None, key_prefix="r"):
    with st.spinner(f"Loading {MODEL_LABEL[name]} (first time only)..."):
        p = score_row(name, ck, X)
    thr = st.slider("Decision threshold (flag the flight as likely late above this)", 0.05, 0.95, float(best_thr), 0.01,
                    key=f"{key_prefix}_thr", help=f"The default ({best_thr:.2f}) gave the best balance between precision and recall "
                    "on the validation months. Lower it to catch more late flights at the cost of more false alarms.")
    label, colour = risk_band(p, base_rate, thr)
    left, right = st.columns([1, 1])
    with left:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=100 * p, number={"suffix": "%", "valueformat": ".0f"},
                                     title={"text": "Chance of leaving 15+ minutes late"},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1a202c", "thickness": 0.25},
                                            "steps": [{"range": [0, 100 * base_rate], "color": "#c6f6d5"},
                                                      {"range": [100 * base_rate, 100 * thr], "color": "#feebc8"},
                                                      {"range": [100 * thr, 100], "color": "#fed7d7"}]}))
        fig.update_layout(height=280, margin=dict(t=60, b=10, l=30, r=30))
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"<h3 style='color:{colour};text-align:center;margin-top:-10px'>{label}</h3>", unsafe_allow_html=True)
        st.caption(f"Green: below the usual late rate ({pct(base_rate)}). Orange: above it. Red: above your threshold ({thr:.2f}).")
    with right:
        st.metric(f"{MODEL_LABEL[name]} says", f"{pct(p)} late", help="The model's estimated probability for this flight.")
        flagged = p >= thr
        st.write("**Decision:** " + ("flag as **likely late**" if flagged else "**not flagged** as late"))
        tt = thresholds_table()
        if tt is not None:
            r = tt.iloc[(tt.threshold - thr).abs().argmin()]
            st.caption(f"At a threshold near {r.threshold:.2f}, flagged flights are really late {pct(r.precision, 0)} of the time (precision) "
                       f"and the rule catches {pct(r.recall, 0)} of all late flights (recall). Figures from the validation months.")
        if actual is not None:
            late, delay = actual
            st.write("**What really happened:** " + (f"**late** (left {delay:.0f} minutes behind schedule)" if late else
                                                      f"**on time** (delay {delay:.0f} minutes)"))
            ok = (flagged and late) or ((not flagged) and (not late))
            st.write("The decision was " + ("**correct**." if ok else "**wrong** for this flight."))
        if saved is not None:
            st.caption(f"Saved final test prediction for this flight (average of 3 training seeds): {pct(saved)}. "
                       "The live number above uses one model trained with seed 0, so the two can differ slightly.")

    st.subheader("Why this answer?")
    if name in EXPLAINABLE:
        c = P.contributions(ck, name, X)
        top = c.reindex(c.abs().sort_values(ascending=False).head(8).index).iloc[::-1]
        labels = [f"{PLAIN.get(f, f)}: {X.iloc[0][f]:.0f}" if isinstance(X.iloc[0][f], (int, float, np.integer, np.floating)) and not pd.isna(X.iloc[0][f])
                  else f"{PLAIN.get(f, f)}: {'unknown' if pd.isna(X.iloc[0][f]) else X.iloc[0][f]}" for f in top.index]
        fig = go.Figure(go.Bar(x=top.values, y=labels, orientation="h", marker_color=[RED if v > 0 else BLUE for v in top.values]))
        fig.update_layout(height=330, margin=dict(t=10, b=40, l=10, r=10), xaxis_title="push on the odds of being late (log-odds)  <- lowers | raises ->")
        st.plotly_chart(fig, width="stretch")
        st.caption("Red bars made the model more worried about this flight, blue bars less. Computed from the model's own tree contributions.")
    else:
        st.info("A per-flight explanation is available for the boosted models (LightGBM, XGBoost, CatBoost). Pick one in the sidebar, "
                "or see the Analysis page for which features matter overall for this model.")

    c1, c2, c3 = st.columns(3)
    show_all = c1.checkbox("Compare all models", key=f"{key_prefix}_all")
    show_both = c2.checkbox("Compare both checkpoints", key=f"{key_prefix}_both")
    show_curve = c3.checkbox("How does the previous flight's delay change this?", key=f"{key_prefix}_curve")
    if show_all:
        models = P.available(ck)
        with st.spinner("Scoring with every available model..."):
            ps = [score_row(m, ck, X) for m in models]
        fig = go.Figure(go.Bar(x=[MODEL_LABEL[m] for m in models], y=[100 * v for v in ps], marker_color=BLUE,
                               text=[f"{100 * v:.0f}%" for v in ps], textposition="outside"))
        fig.update_layout(height=320, yaxis_title="chance of being late (%)", yaxis_range=[0, 105], margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Do the models agree? Large spreads mean the flight is hard to call.")
    if show_both:
        other = "T360" if ck == "T30" else "T30"
        if name in P.available(other):
            p2 = score_row(name, other, X)
            fig = go.Figure(go.Bar(x=[CHECKPOINT_LABEL["T30"], CHECKPOINT_LABEL["T360"]],
                                   y=[100 * (p if ck == "T30" else p2), 100 * (p2 if ck == "T30" else p)], marker_color=[BLUE, ORANGE]))
            fig.update_layout(height=300, yaxis_title="chance of being late (%)", yaxis_range=[0, 105], margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
            st.caption("Both models get exactly the same inputs here. Six hours ahead, the previous flight's status is usually "
                       "unknown, so for a realistic 6-hour view clear that information (choose 'not landed yet').")
    if show_curve:
        delays = np.arange(-30, 125, 5)
        rows = pd.concat([X] * len(delays), ignore_index=True)
        rows["prev_landed_by_T"] = 1
        rows["prev_arr_delay_T"] = delays.astype(float)
        probs = P.predict(ck, name, rows)
        fig = go.Figure(go.Scatter(x=delays, y=100 * probs, mode="lines+markers", line=dict(color=RED)))
        fig.update_layout(height=300, xaxis_title="previous flight's arrival delay (minutes; negative = early)", yaxis_title="chance of being late (%)",
                          margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Everything else held fixed. A late previous flight is the strongest warning sign half an hour before departure.")


if mode.startswith("Replay"):
    tf = load_test_flights(ck)
    saved_all = load_test_predictions(ck)
    st.subheader("1. Pick a flight from 8 to 31 December 2015")
    st.caption("These flights were never used to train or tune any model. Everything below is computed live by the saved model.")
    c1, c2, c3 = st.columns(3)
    days = c1.date_input("Dates", (date(2015, 12, 8), date(2015, 12, 31)), min_value=date(2015, 12, 8), max_value=date(2015, 12, 31))
    airline = c2.selectbox("Airline", ["All"] + sorted(tf.AIRLINE.dropna().unique()))
    origin = c3.selectbox("Departing from", ["All"] + sorted(tf.ORIGIN_AIRPORT.dropna().unique()), index=0)
    lo, hi = (days[0], days[1]) if isinstance(days, (tuple, list)) and len(days) == 2 else (days[0] if isinstance(days, (tuple, list)) else days,) * 2
    m = (tf.sched_dep_utc.dt.date >= lo) & (tf.sched_dep_utc.dt.date <= hi)
    if airline != "All":
        m &= tf.AIRLINE == airline
    if origin != "All":
        m &= tf.ORIGIN_AIRPORT == origin
    sub = tf[m]
    st.write(f"{len(sub):,} flights match" + (" (showing the first 300)" if len(sub) > 300 else ""))
    if sub.empty:
        st.warning("No flights match. Widen the filters.")
        st.stop()
    sub = sub.head(300)
    labels = {i: f"{r.sched_dep_utc:%b %d} | {int(r.dep_hour):02d}h local | {r.AIRLINE} {r.ORIGIN_AIRPORT} to {r.DESTINATION_AIRPORT}" for i, r in sub.iterrows()}
    idx = st.selectbox("Flight", list(sub.index), format_func=lambda i: labels[i])
    r = tf.loc[idx]
    st.subheader("2. The model's answer")
    X = P.make_rows([r[FEATURES].to_dict()])
    with st.expander("The 25 inputs the model saw for this flight"):
        st.dataframe(pd.DataFrame({"input": [PLAIN[f] for f in FEATURES], "value": [("unknown" if pd.isna(X.iloc[0][f]) else X.iloc[0][f]) for f in FEATURES]})
                     .astype(str), hide_index=True, width="stretch")
    saved = float(saved_all.loc[idx, f"p_late_{name}"]) if f"p_late_{name}" in saved_all.columns else None
    show_result(X, actual=(bool(r.LATE), float(r.DEPARTURE_DELAY)), saved=saved, key_prefix="replay")

else:
    st.subheader("1. Describe the flight")
    st.caption("Everything has a sensible starting value. Change only what you know; leave the rest.")
    d = P.defaults(ck)
    a, b, c = st.columns(3)
    when = a.date_input("Scheduled departure date", date(2015, 12, 15), min_value=date(2015, 1, 1), max_value=date(2015, 12, 31))
    hour = b.slider("Scheduled departure hour (local time)", 0, 23, 17)
    airline = c.selectbox("Airline", d["airlines"], index=d["airlines"].index("UA") if "UA" in d["airlines"] else 0)
    a, b = st.columns(2)
    origin = a.selectbox("Departing from", d["origins"], index=d["origins"].index("ORD") if "ORD" in d["origins"] else 0)
    dests = [x for x in d["destinations"] if x != origin]
    dest = b.selectbox("Flying to", dests, index=dests.index("EWR") if "EWR" in dests else 0)
    dist0, time0 = P.route_defaults(ck, origin, dest)
    a, b = st.columns(2)
    distance = a.number_input("Route distance (miles)", 50, 5000, dist0, key=f"dist_{origin}_{dest}")
    sched_time = b.number_input("Scheduled flight time (minutes)", 20, 700, time0, key=f"time_{origin}_{dest}")

    st.markdown("**The aircraft**")
    prev_default = 0 if ck == "T30" else 1
    prev = st.radio("Has the aircraft's previous flight landed yet?", ["Landed already", "Not landed yet (or unknown)"], index=prev_default, horizontal=True)
    prev_delay = None
    if prev == "Landed already":
        prev_delay = st.slider("How late did it arrive? (minutes, negative = early)", -30, 180, 0)

    hd = P.hour_defaults(ck, origin, hour)
    st.markdown("**The airport right now**")
    air = st.radio("Airport conditions", ["Typical for this airport and hour", "I will enter them", "Unknown"], horizontal=True)
    sched_deps, turn, cnt, late_rate, mean_delay = (hd.get("origin_sched_deps_hr"), hd.get("turn_slack_min"), hd.get("origin_dep_cnt_120"),
                                                    hd.get("origin_late_rate_120"), hd.get("origin_mean_delay_120"))
    if air == "I will enter them":
        a, b, c = st.columns(3)
        cnt = a.number_input("Departures from this airport in the last 2 hours", 0, 400, int(round(cnt or 60)))
        late_rate = b.slider("Share of those that were late", 0.0, 1.0, float(round(late_rate if late_rate is not None else 0.2, 2)), 0.01)
        mean_delay = c.number_input("Their average delay (minutes)", -30.0, 180.0, float(round(mean_delay if mean_delay is not None else 8.0, 1)))
    elif air == "Unknown":
        cnt = late_rate = mean_delay = None

    st.markdown("**The weather**")
    wmode = st.radio("Weather at the origin", ["Typical for this airport and month", "I will enter it", "Unknown"], horizontal=True)
    w = P.weather_defaults(ck, origin, when.month)
    if wmode == "I will enter it":
        a, b, c, e = st.columns(4)
        w["wx_vsby"] = a.slider("Visibility (miles)", 0.0, 10.0, float(w.get("wx_vsby") or 10.0), 0.25)
        w["wx_sknt"] = b.slider("Wind speed (knots)", 0, 50, int(w.get("wx_sknt") or 8))
        w["wx_p01i"] = c.slider("Rain in the last hour (inches)", 0.0, 1.0, float(w.get("wx_p01i") or 0.0), 0.01)
        w["wx_tmpf"] = e.slider("Temperature (F)", -20, 110, int(w.get("wx_tmpf") or 50))
        w["wx_skyc1"] = st.selectbox("Sky cover", d["sky_values"], index=d["sky_values"].index(w["wx_skyc1"]) if w.get("wx_skyc1") in d["sky_values"] else 0)
    elif wmode == "Unknown":
        w = {k: None for k in w}

    row = {"dep_hour": hour, "dow": when.weekday(), "MONTH": when.month, "AIRLINE": airline, "ORIGIN_AIRPORT": origin, "DESTINATION_AIRPORT": dest,
           "DISTANCE": int(distance), "SCHEDULED_TIME": float(sched_time), "origin_sched_deps_hr": sched_deps, "turn_slack_min": turn,
           "prev_landed_by_T": 1 if prev == "Landed already" else 0, "prev_arr_delay_T": prev_delay,
           "origin_dep_cnt_120": cnt, "origin_late_rate_120": late_rate, "origin_mean_delay_120": mean_delay,
           **{k: w.get(k) for k in ["wx_tmpf", "wx_dwpf", "wx_relh", "wx_drct", "wx_sknt", "wx_gust", "wx_vsby", "wx_p01i", "wx_skyc1", "wx_age_min"]}}
    X = P.make_rows([row])
    unknown = [PLAIN[f] for f in FEATURES if pd.isna(X.iloc[0][f])]
    st.subheader("2. The model's answer")
    st.caption(f"{len(FEATURES) - len(unknown)} of 25 inputs known." + (f" Unknown to the model: {', '.join(unknown[:6])}{'...' if len(unknown) > 6 else ''}." if unknown else ""))
    if ck == "T30" and prev != "Landed already":
        st.warning("Half an hour before departure, a previous flight that has not landed is a strong warning sign "
                   "(about 79% of such flights in the data left late). Make sure this matches your situation.")
    show_result(X, key_prefix="whatif")
