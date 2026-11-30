import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_ui import get_predictor, load_csv, setup, show_image, sidebar
from predictor import CHECKPOINT_LABEL, MODEL_LABEL

setup("Compare models", "📊")
P = get_predictor()
ck, _ = sidebar(P, with_model=False)

st.title("Compare the models")
st.write(f"Ten models were benchmarked on the same five validation months, three random seeds each, then tested once on December. Showing **{CHECKPOINT_LABEL[ck]}**.")

tab1, tab2, tab3, tab4 = st.tabs(["Benchmark", "Before and after tuning", "Cross-validation vs final test", "Speed and size"])

with tab1:
    bt = load_csv("results/benchmark/benchmark_table.csv")
    if bt is not None:
        t = bt[bt.checkpoint == ck].drop(columns=["checkpoint"])
        t["model"] = t.model.map(lambda m: MODEL_LABEL.get(m, m))
        st.dataframe(t.rename(columns={"model": "Model", "runs": "Runs", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "pr_lift": "PR-lift",
                                       "brier": "Brier score", "fit_seconds": "Training time (s, inflated)"}), hide_index=True, width="stretch")
        st.caption("Mean ± standard deviation over 5 validation months and 3 seeds. ROC-AUC and PR-AUC: higher is better; Brier score: lower is better. "
                   "Training times are inflated because several models trained side by side; see the 'Speed and size' tab for clean timings.")
    show_image(f"results/report/fig_models_{ck}.png", "Tuned models, mean and spread over folds and seeds")
    show_image(f"results/benchmark/roc_by_fold_{ck}.png", "Every model gets worse in September and October, when only about 13% of flights are late")

with tab2:
    show_image(f"results/report/fig_tuned_vs_untuned_{ck}.png", "Same model, default settings against tuned settings")
    g = load_csv("results/benchmark/tuning_gain.csv")
    if g is not None:
        g = g[(g.checkpoint == ck) & (g.model != "majority")].copy()
        g["model"] = g.model.map(lambda m: MODEL_LABEL.get(m, m))
        st.dataframe(g[["model", "roc_auc_default", "roc_auc_tuned", "roc_gain", "pr_gain"]].rename(columns={
            "model": "Model", "roc_auc_default": "ROC-AUC untuned", "roc_auc_tuned": "ROC-AUC tuned", "roc_gain": "ROC-AUC change", "pr_gain": "PR-AUC change"}),
            hide_index=True, width="stretch")
    st.caption("Tuning helped almost every model a little, and weaker models more. CatBoost at 6 hours ahead got slightly worse.")

with tab3:
    show_image("results/report/fig_cv_vs_test.png", "ROC-AUC in cross-validation (July to November) and on the final December test, with 95% confidence intervals")
    for c in ("T30", "T360"):
        tt = load_csv(f"results/final/test_{c}.csv")
        if tt is not None and c == ck:
            tt = tt.copy()
            tt["model"] = tt.model.map(lambda m: MODEL_LABEL.get(m, m))
            st.dataframe(tt[["test_rank_roc", "model", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "pr_auc", "pr_lift", "brier", "cv_roc_auc"]].rename(columns={
                "test_rank_roc": "Rank", "model": "Model", "roc_auc": "Test ROC-AUC", "roc_auc_ci_low": "CI low", "roc_auc_ci_high": "CI high",
                "pr_auc": "PR-AUC", "pr_lift": "PR-lift", "brier": "Brier", "cv_roc_auc": "CV ROC-AUC"}).round(4), hide_index=True, width="stretch")
    st.caption("The test month has more late flights (24% against 13 to 23%), which raises PR-AUC without making the model better, so compare PR-lift across periods.")

with tab4:
    e = load_csv("results/efficiency/efficiency_summary.csv")
    if e is not None:
        x = e[e.checkpoint == ck].copy()
        x["model"] = x.model.map(lambda m: MODEL_LABEL.get(m, m))
        st.dataframe(x[["model", "hardware", "fit_seconds", "predict_seconds_month", "microseconds_per_flight", "single_flight_ms", "model_size_mb", "roc_auc"]].rename(columns={
            "model": "Model", "hardware": "Hardware", "fit_seconds": "Training (s)", "predict_seconds_month": "Score a month (s)",
            "microseconds_per_flight": "Microseconds per flight", "single_flight_ms": "One flight (ms)", "model_size_mb": "Size (MB)", "roc_auc": "ROC-AUC (Nov fold)"}),
            hide_index=True, width="stretch")
    show_image(f"results/efficiency/fig_efficiency_{ck}.png", "Orange bars ran on the GPU, green on the CPU. Log scale.")
    show_image(f"results/efficiency/fig_tradeoff_{ck}.png", "Accuracy against training cost; bubble size is model size")
