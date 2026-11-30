import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_ui import get_predictor, load_csv, setup, show_image, sidebar

setup("Analysis", "🧪")
P = get_predictor()
ck, _ = sidebar(P, with_model=False)

st.title("What the analyses show")
st.write("Each tab is one extra analysis. Charts follow the checkpoint chosen in the sidebar where they exist for both.")

tabs = st.tabs(["Which information matters", "Where models fail", "Feature importance", "Explanations (SHAP)", "Can we trust the probabilities?",
                "Decision threshold", "Other tests", "The data (EDA)"])

with tabs[0]:
    st.markdown("**Feature-group ablation.** The model is trained with a group of features removed, and with each group alone. "
                "Half an hour ahead, the aircraft group (did the previous flight land, how late) matters most. Six hours ahead it contributes almost nothing, "
                "because the previous flight has usually not landed yet.")
    show_image(f"results/ablation_models/fig_ablation_models_{ck}.png", "All models, change in ROC-AUC against the full model")
    show_image(f"results/ablation/ablation_{ck}.png", "LightGBM, five validation months")
    md = os.path.join("results", "ablation_models", "ablation_all_models.md")
    if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), md)):
        with st.expander("Table"):
            st.markdown(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), md), encoding="utf-8").read())

with tabs[1]:
    st.markdown("**Error analysis across models.** Where do the models rank flights badly, which kind of mistake do they make, "
                "and do different models fail on the same flights?")
    show_image(f"results/error_analysis/error_rates_{ck}.png")
    show_image(f"results/error_analysis/segment_auc_{ck}.png")
    show_image(f"results/error_analysis/error_overlap_{ck}.png")
    show_image(f"results/error_analysis/hard_flights_{ck}.png")
    t = load_csv(f"results/error_analysis/error_rates_{ck}.csv")
    if t is not None:
        with st.expander("Table"):
            st.dataframe(t.round(4), hide_index=True, width="stretch")

with tabs[2]:
    st.markdown("**Permutation importance across models.** One feature at a time is shuffled, and the drop in ROC-AUC shows how much the model relied on it.")
    show_image(f"results/efficiency/fig_perm_importance_{ck}.png")

with tabs[3]:
    st.markdown("**SHAP (LightGBM).** How each feature pushes individual predictions up or down.")
    show_image(f"results/analysis/shap_importance_{ck}.png")
    show_image(f"results/analysis/shap_dependence_{ck}.png")

with tabs[4]:
    st.markdown("**Calibration.** If the model says 30%, are about 30% of those flights really late? The boosted models are already well calibrated, "
                "and Platt or isotonic scaling reduces the remaining error a little.")
    show_image(f"results/analysis/calibration_{ck}.png")
    t = load_csv("results/analysis/calibration_summary.csv")
    if t is not None:
        with st.expander("Table"):
            st.dataframe(t[t.checkpoint == ck].round(4), hide_index=True, width="stretch")

with tabs[5]:
    st.markdown("**Turning probabilities into decisions.** Precision and recall as the threshold moves, and what happens if you flag only the riskiest flights.")
    show_image(f"results/analysis/threshold_{ck}.png")
    t = load_csv("results/analysis/operating_points.csv")
    if t is not None:
        st.dataframe(t[t.checkpoint == ck].drop(columns=["checkpoint"]).round(3), hide_index=True, width="stretch")

with tabs[6]:
    st.markdown("**Does older data help?** Training on all earlier data beat training on only the last 90 days in every month.")
    show_image(f"results/analysis/drift_{ck}.png")
    st.markdown("**Does PCA help logistic regression?** No: more variance kept is better, and none beats the version without PCA.")
    show_image("results/analysis/pca_sweep.png")
    st.markdown("**Do class weights help?** They do not improve ranking and damage the probabilities.")
    show_image("results/analysis/imbalance.png")

with tabs[7]:
    for f, cap in [("late_rate_by_group.png", "Late rate by month, weekday, hour, airline and airport"),
                   ("late_rate_vs_prev_delay.png", "Late rate against the previous flight's delay"),
                   ("late_rate_vs_weather.png", "Late rate against weather"), ("delay_distribution.png", "How long are the delays?"),
                   ("missing_values.png", "Missing values per feature"), ("weather_coverage_by_airport.png", "Weather coverage by airport")]:
        show_image(f"results/eda/{f}", cap)
