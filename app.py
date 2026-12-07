import io
from pathlib import Path
import pandas as pd
import streamlit as st

from src.data_loader import load_and_validate_csv
from src.metrics import evaluate_crop_models
from src.visualizer import plot_growth_curves, plot_residuals


st.set_page_config(
    page_title="AgriCurve | Multi-Crop Growth Analysis",
    page_icon="🌱",
    layout="wide",
)

DATA_DIR = Path(__file__).resolve().parent / "data"


def get_default_manual_df():
    return pd.DataFrame(
        [
            {"crop": "Maize", "day": 10, "height_cm": 21.8},
            {"crop": "Maize", "day": 20, "height_cm": 52.1},
            {"crop": "Maize", "day": 30, "height_cm": 101.2},
            {"crop": "Maize", "day": 40, "height_cm": 164.0},
            {"crop": "Maize", "day": 50, "height_cm": 212.3},
            {"crop": "Rice", "day": 10, "height_cm": 33.6},
            {"crop": "Rice", "day": 20, "height_cm": 60.4},
            {"crop": "Rice", "day": 30, "height_cm": 80.5},
            {"crop": "Rice", "day": 40, "height_cm": 94.6},
            {"crop": "Rice", "day": 50, "height_cm": 103.5},
        ]
    )


st.title("🌱 AgriCurve: Multi-Crop Plant Height Analysis & Prediction")
st.caption(
    "Numerical Curve-Fitting Engine (Linear, Polynomial, Exponential, Power-Law, Logarithmic) "
    "using Custom Normal-Equation Least Squares & Gaussian Elimination"
)

# --- Sidebar: Data Input & Model Configuration ---
with st.sidebar:
    st.header("1. Data Source")
    input_mode = st.radio(
        "Choose input method:",
        ["Sample Dataset", "Upload CSV", "Manual Data Entry"],
    )

    raw_source = None
    if input_mode == "Sample Dataset":
        sample_options = {
            "Synthetic Noisy (Maize, Rice, Wheat)": DATA_DIR / "synthetic_noisy.csv",
            "Real Crop Growth Trial (Days 10–60)": DATA_DIR / "real_crop_growth.csv",
            "Synthetic Clean (Exact Curves)": DATA_DIR / "synthetic_clean.csv",
            "Edge Cases (Safeguard Stress Test)": DATA_DIR / "edge_cases.csv",
        }
        chosen_sample = st.selectbox("Select built-in dataset:", list(sample_options.keys()))
        raw_source = sample_options[chosen_sample]

    elif input_mode == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload CSV with columns: crop, day, height_cm",
            type=["csv"],
        )
        if uploaded_file is not None:
            raw_source = uploaded_file

    else:
        st.info("Edit rows below or add new crops/days directly in the main panel.")

    st.divider()
    st.header("2. Numerical Settings")
    poly_degree = st.slider("Polynomial Degree (m)", min_value=2, max_value=5, value=2, step=1)
    val_ratio = st.slider(
        "Validation Holdout Ratio",
        min_value=0.0,
        max_value=0.4,
        value=0.2,
        step=0.05,
        help="Fraction of latest observations held out per crop to evaluate validation error.",
    )
    target_day = st.number_input(
        "Target Prediction Day (d)",
        min_value=1,
        max_value=365,
        value=60,
        step=1,
    )

# Handle Manual Data Entry in main view if selected
if input_mode == "Manual Data Entry":
    st.subheader("Manual Plant Height Observations")
    edited_df = st.data_editor(
        get_default_manual_df(),
        num_rows="dynamic",
        use_container_width=True,
        key="manual_editor",
    )
    csv_buffer = io.StringIO()
    edited_df.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)
    raw_source = csv_buffer

if raw_source is None:
    st.info("👈 Upload a CSV file from the sidebar or switch to a Sample Dataset to begin.")
    st.stop()

# --- Load & Validate Input Data ---
try:
    crop_datasets, cleaning_warnings = load_and_validate_csv(raw_source)
except Exception as exc:
    st.error(f"Dataset validation error: {exc}")
    st.stop()

if cleaning_warnings:
    with st.expander(f"⚠️ Data Cleaning & Domain Safeguard Notices ({len(cleaning_warnings)})", expanded=True):
        for msg in cleaning_warnings:
            st.warning(msg)

# --- Evaluate All Crops ---
all_crop_results = {}
overview_rows = []

for crop_name, df in crop_datasets.items():
    res = evaluate_crop_models(
        days=df["day"].to_numpy(),
        heights=df["height_cm"].to_numpy(),
        poly_degree=poly_degree,
        val_ratio=val_ratio,
        target_day=float(target_day),
    )
    all_crop_results[crop_name] = res

    best_name = res["best_model_name"]
    summary_df = res["summary_df"]
    if best_name and not summary_df.empty:
        best_row = summary_df[summary_df["Model"] == best_name].iloc[0]
        overview_rows.append(
            {
                "Crop": crop_name,
                "Observations": len(df),
                "Observed Day Range": f"{df['day'].min():g} – {df['day'].max():g}",
                "Best Model": best_name,
                "Equation": best_row["Equation"],
                "Val RMSE (cm)": best_row["Val RMSE"],
                "Full R²": best_row["Full R²"],
                f"Day-{target_day} Pred (cm)": best_row[f"Day-{target_day:g} Pred (cm)"],
                "Safeguard Status": best_row["Warnings"],
            }
        )
    else:
        overview_rows.append(
            {
                "Crop": crop_name,
                "Observations": len(df),
                "Observed Day Range": f"{df['day'].min():g} – {df['day'].max():g}",
                "Best Model": "Insufficient Data",
                "Equation": "—",
                "Val RMSE (cm)": None,
                "Full R²": None,
                f"Day-{target_day} Pred (cm)": None,
                "Safeguard Status": "; ".join(res["model_errors"].values()),
            }
        )

# --- Section 1: Multi-Crop Prediction Overview ---
st.subheader(f"📊 Multi-Crop Overview & Day-{target_day} Estimates")
overview_df = pd.DataFrame(overview_rows)
st.dataframe(overview_df, use_container_width=True, hide_index=True)

# --- Section 2: Detailed Crop-by-Crop Analysis ---
st.divider()
crop_names = list(crop_datasets.keys())
selected_crop = st.selectbox("Select Crop for Detailed Curve & Residual Inspection:", crop_names)

crop_df = crop_datasets[selected_crop]
crop_res = all_crop_results[selected_crop]
summary_df = crop_res["summary_df"]
full_models = crop_res["full_models"]
model_errors = crop_res["model_errors"]
best_model_name = crop_res["best_model_name"]

if model_errors:
    for m_name, err_msg in model_errors.items():
        st.error(f"**{m_name}** could not be fitted for {selected_crop}: {err_msg}")

if summary_df.empty:
    st.warning(f"No candidate models could be fitted for **{selected_crop}**. Add more distinct observations.")
    st.stop()

# Key KPI metrics for the selected crop
best_row = summary_df[summary_df["Model"] == best_model_name].iloc[0]
pred_col = f"Day-{target_day:g} Pred (cm)"

col1, col2, col3, col4 = st.columns(4)
col1.metric("Top-Ranked Model", best_model_name)
col2.metric(
    f"Day-{target_day} Predicted Height",
    f"{best_row[pred_col]:.2f} cm" if pd.notna(best_row[pred_col]) else "Rejected",
)
col3.metric(
    "Validation RMSE",
    f"{best_row['Val RMSE']:.3f} cm" if pd.notna(best_row["Val RMSE"]) else f"{best_row['Full RMSE']:.3f} cm (Train)",
)
col4.metric("Full-Fit R²", f"{best_row['Full R²']:.4f}" if pd.notna(best_row["Full R²"]) else "N/A")

if best_row["Warnings"] != "OK":
    st.warning(f"**Prediction Safeguard Notice ({best_model_name}):** {best_row['Warnings']}")

# Model Comparison Table
st.markdown(f"### Candidate Model Comparison — {selected_crop}")
display_df = summary_df.drop(columns=["Valid Pred"])
st.dataframe(
    display_df.style.format(
        {
            "Train RMSE": "{:.4f}",
            "Val RMSE": "{:.4f}",
            "Val MAE": "{:.4f}",
            "Val R²": "{:.4f}",
            "Full RMSE": "{:.4f}",
            "Full R²": "{:.4f}",
            "Full SSE": "{:.4f}",
            pred_col: "{:.2f}",
        },
        na_rep="—",
    ),
    use_container_width=True,
    hide_index=True,
)

# Interactive Model Filter for Plots
available_models = list(full_models.keys())
chosen_plot_models = st.multiselect(
    "Models shown in plots:",
    options=available_models,
    default=available_models,
)

tab_growth, tab_residuals, tab_data = st.tabs(
    ["📈 Growth Curves & Prediction", "📉 Residual Diagnostics", "📋 Cleaned Observations"]
)

with tab_growth:
    fig_growth = plot_growth_curves(
        crop_name=selected_crop,
        split_data=crop_res["split"],
        full_models=full_models,
        best_model_name=best_model_name,
        target_day=float(target_day),
        selected_models=chosen_plot_models,
    )
    st.plotly_chart(fig_growth, use_container_width=True)

with tab_residuals:
    fig_res = plot_residuals(
        crop_name=selected_crop,
        days=crop_df["day"].to_numpy(),
        full_models=full_models,
        selected_models=chosen_plot_models,
    )
    st.plotly_chart(fig_res, use_container_width=True)

with tab_data:
    obs_table = crop_df.copy()
    if best_model_name in full_models:
        obs_table[f"Fitted ({best_model_name})"] = full_models[best_model_name]["fitted_values"]
        obs_table["Residual (cm)"] = full_models[best_model_name]["residuals"]
    st.dataframe(obs_table, use_container_width=True, hide_index=True)

# --- Section 3: Export Results to CSV ---
st.divider()
export_frames = []
for c_name, c_res in all_crop_results.items():
    if not c_res["summary_df"].empty:
        df_copy = c_res["summary_df"].copy()
        df_copy.insert(0, "Crop", c_name)
        export_frames.append(df_copy)

if export_frames:
    full_export_df = pd.concat(export_frames, ignore_index=True)
    csv_bytes = full_export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Full Multi-Crop Analysis Report (CSV)",
        data=csv_bytes,
        file_name=f"agricurve_day{target_day}_report.csv",
        mime="text/csv",
    )