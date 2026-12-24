import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# ==========================================
# 1. PAGE CONFIG & DISPLAY ORDER
# ==========================================
st.set_page_config(
    page_title="Paddy Yield Predictor & Advisor",
    layout="wide",
)

BASE_DIR = Path(__file__).parent

# Ordered logically for the UI (Farm setup -> chronological crop stages)
DISPLAY_LABELS = {
    "Hectares": "Farm Size (Hectares)",
    "Nursery area (Cents)": "Nursery Area (Cents)",
    "Seedrate(in Kg)": "Seed Quantity (kg)",
    "LP_nurseryarea(in Tonnes)": "Nursery Organic Manure (Tonnes)",
    "LP_Mainfield(in Tonnes)": "Mainfield Organic Manure (Tonnes)",
    "DAP_20days": "DAP Fertiliser at Day 20 (kg)",
    "Weed28D_thiobencarb": "Herbicide at Day 28 (ml)",
    "Urea_40Days": "Urea Fertiliser at Day 40 (kg)",
    "Potassh_50Days": "Potash Fertiliser at Day 50 (kg)",
    "Pest_60Day(in ml)": "Pesticide at Day 60 (ml)",
    "Micronutrients_70Days": "Micronutrients at Day 70 (kg)",
    "Trash(in bundles)": "Crop Residue / Trash (Bundles)",
}

TOP_5_FEATURES = {
    "Nursery Area (Cents)",
    "Micronutrients at Day 70 (kg)",
    "Pesticide at Day 60 (ml)",
    "Farm Size (Hectares)",
    "Urea Fertiliser at Day 40 (kg)",
}

# ==========================================
# 2. CACHED MODEL & DATA LOADERS
# ==========================================
@st.cache_resource
def load_model(model_path: Path):
    return joblib.load(model_path)


@st.cache_data
def load_metadata_and_data(metadata_path: Path, data_path: Path):
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    df = pd.read_csv(data_path)
    return metadata, df


model = load_model(BASE_DIR / "best_model.pkl")
metadata, df_clean = load_metadata_and_data(
    BASE_DIR / "model_metadata.json",
    BASE_DIR / "paddydataset_cleaned.csv",
)

# ==========================================
# 3. HEADER & LIVE SIDEBAR INPUTS
# ==========================================
st.title("Paddy Yield Predictor")
st.caption("Decision-support dashboard for Paddy Cultivation (SDG 2: Zero Hunger)")

user_inputs = {}
ui_features = [f for f in DISPLAY_LABELS if f in metadata["selected_features"]] + [
    f for f in metadata["selected_features"] if f not in DISPLAY_LABELS
]
ui_features = [f for f in DISPLAY_LABELS if f in metadata["selected_features"]] + [
    f for f in metadata["selected_features"] if f not in DISPLAY_LABELS
]
ui_features.sort(key=lambda f: DISPLAY_LABELS.get(f, f) not in TOP_5_FEATURES)
with st.sidebar:
    st.header("Farming Inputs")
    st.caption(
        f"Model: **{metadata['model_name']}** ({len(metadata['selected_features'])} features)"
    )

    def _sync_input(target_key, source_key):
        st.session_state[target_key] = st.session_state[source_key]

    for col in ui_features:
        clean_label = DISPLAY_LABELS.get(col, col)
        col_min = float(df_clean[col].min())
        col_max = float(df_clean[col].max())
        col_med = float(df_clean[col].median())

        if col == "Hectares":
            col_min = max(col_min, 0.1)  # Guard against division by zero

        step = (col_max - col_min) / 100

        if clean_label in TOP_5_FEATURES:
            num_key = f"num_{col}"
            sld_key = f"sld_{col}"
            default_val = max(col_med, col_min)

            if num_key not in st.session_state:
                st.session_state[num_key] = default_val
            if sld_key not in st.session_state:
                st.session_state[sld_key] = default_val

            st.markdown(f"**{clean_label}**")
            col_num, col_sld = st.columns([1, 2])

            with col_num:
                st.number_input(
                    clean_label,
                    min_value=col_min,
                    max_value=col_max,
                    step=step,
                    key=num_key,
                    on_change=_sync_input,
                    args=(sld_key, num_key),
                    label_visibility="collapsed",
                )

            with col_sld:
                st.slider(
                    clean_label,
                    min_value=col_min,
                    max_value=col_max,
                    step=step,
                    key=sld_key,
                    on_change=_sync_input,
                    args=(num_key, sld_key),
                    label_visibility="collapsed",
                )

            user_inputs[col] = st.session_state[num_key]

        else:
            user_inputs[col] = st.number_input(
                clean_label,
                min_value=col_min,
                max_value=col_max,
                value=max(col_med, col_min),
                step=step,
            )

# ==========================================
# 4. COMPUTE PREDICTION & BASELINES
# ==========================================
# Reorder columns to match exact training feature order
input_df = pd.DataFrame([user_inputs])[metadata["selected_features"]]
predicted_yield = float(model.predict(input_df)[0])

target_col = metadata.get("target", "Paddy yield(in Kg)")
dataset_mean_yield = float(df_clean[target_col].mean())
dataset_mean_per_ha = float((df_clean[target_col] / df_clean["Hectares"]).mean())

# ==========================================
# 5. MAIN DASHBOARD TABS
# ==========================================
tab_forecast, tab_performance = st.tabs(
    ["Yield Forecast", "Model Performance & Historical Insights"]
)

with tab_forecast:
    hectares = user_inputs["Hectares"]
    yield_per_ha = predicted_yield / hectares
    diff_pct = ((yield_per_ha - dataset_mean_per_ha) / dataset_mean_per_ha) * 100

    col1, col2 = st.columns(2)
    col1.metric(
        label="Predicted Total Paddy Yield",
        value=f"{predicted_yield:,.0f} kg",
        delta=f"{predicted_yield - dataset_mean_yield:+,.0f} kg vs dataset average",
    )
    col2.metric(
        label="Predicted Yield per Hectare",
        value=f"{yield_per_ha:,.0f} kg/ha",
        delta=f"{diff_pct:+.1f}% vs regional benchmark ({dataset_mean_per_ha:,.0f} kg/ha)",
    )

    st.subheader("Crop-Management Guidance")
    if yield_per_ha >= dataset_mean_per_ha * 1.05:
        st.success(
            "**High Yield Projection:** Your configured farm inputs indicate above-average productivity."
        )
    elif yield_per_ha >= dataset_mean_per_ha * 0.95:
        st.info(
            "**Standard Yield Projection:** Your predicted output aligns closely with the historical regional baseline."
        )
    else:
        st.warning(
            "**Below-Benchmark Yield Alert:** Your predicted yield falls below typical regional performance."
        )

    underlying = model.named_steps["model"] if hasattr(model, "named_steps") else model
    if hasattr(underlying, "feature_importances_"):
        st.subheader("Key Factors Behind This Prediction (Feature Importance)")
        imp_df = pd.DataFrame(
            {
                "Feature": [
                    DISPLAY_LABELS.get(f, f) for f in metadata["selected_features"]
                ],
                "Importance": underlying.feature_importances_,
            }
        ).sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#81c784", "#1b5e20"],
        )
        fig_imp.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_imp, width="stretch")

with tab_performance:
    st.subheader("Regression Model Evaluation Metrics")
    st.caption(f"Selected Best Model: **{metadata['model_name']}**")

    metrics = metadata["test_metrics"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Test R² Score", f"{metrics['R2']:.4f}")
    m2.metric("Test RMSE", f"{metrics['RMSE']:,.1f} kg")
    m3.metric("Test MAE", f"{metrics['MAE']:,.1f} kg")

    st.divider()
    st.subheader("Historical Paddy Yield Distribution")

    fig_hist = px.histogram(
        df_clean,
        x=target_col,
        nbins=30,
        title=f"Cleaned Dataset Yield Distribution (n = {len(df_clean):,} records)",
        color_discrete_sequence=["#2e7d32"],
    )
    fig_hist.add_vline(
        x=predicted_yield,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Your Prediction ({predicted_yield:,.0f} kg)",
        annotation_position="top right",
    )
    st.plotly_chart(fig_hist, width="stretch", key=f"hist_{predicted_yield:.2f}")