import numpy as np
import plotly.graph_objects as go


MODEL_COLORS = {
    "Linear": "#1f77b4",
    "Exponential": "#d62728",
    "Power-law": "#9467bd",
    "Logarithmic": "#2ca02c",
}


def _get_model_color(model_name):
    if model_name in MODEL_COLORS:
        return MODEL_COLORS[model_name]
    if model_name.startswith("Polynomial"):
        return "#ff7f0e"
    return "#17becf"


def plot_growth_curves(
    crop_name,
    split_data,
    full_models,
    best_model_name,
    target_day=60.0,
    selected_models=None,
):
    """
    Create an interactive Plotly chart showing training observations, validation points,
    smooth fitted curves, and the Day-N prediction marker without text overlap.
    """
    fig = go.Figure()

    train_d = split_data["train_days"]
    train_h = split_data["train_heights"]
    val_d = split_data["val_days"]
    val_h = split_data["val_heights"]

    all_d = np.concatenate([train_d, val_d]) if val_d.size > 0 else train_d
    all_h = np.concatenate([train_h, val_h]) if val_h.size > 0 else train_h

    min_d = max(0.5, float(np.min(all_d)) * 0.85)
    max_d = max(float(np.max(all_d)), float(target_day)) * 1.08
    grid_d = np.linspace(min_d, max_d, 250)

    max_plotted_y = float(np.max(all_h))

    # 1. Plot fitted curves
    for model_name, model_info in full_models.items():
        if selected_models is not None and model_name not in selected_models:
            continue

        grid_h = np.asarray(model_info["predict"](grid_d), dtype=float)
        valid_mask = (
            np.isfinite(grid_h)
            & (grid_h >= -50)
            & (grid_h <= float(np.max(all_h)) * 3.0)
        )
        if not np.any(valid_mask):
            continue

        max_plotted_y = max(max_plotted_y, float(np.max(grid_h[valid_mask])))
        is_best = model_name == best_model_name
        color = _get_model_color(model_name)

        fig.add_trace(
            go.Scatter(
                x=grid_d[valid_mask],
                y=grid_h[valid_mask],
                mode="lines",
                name=f"{model_name} {'★' if is_best else ''}".strip(),
                line=dict(
                    color=color,
                    width=3.5 if is_best else 1.8,
                    dash="solid" if is_best else "dash",
                ),
                hovertemplate=f"<b>{model_name}</b><br>Day: %{{x:.1f}}<br>Pred Height: %{{y:.2f}} cm<extra></extra>",
            )
        )

    # 2. Plot training observations
    fig.add_trace(
        go.Scatter(
            x=train_d,
            y=train_h,
            mode="markers",
            name="Train Observations",
            marker=dict(color="#e5e7eb", size=9, symbol="circle", line=dict(width=1.5, color="#111827")),
            hovertemplate="<b>Observed (Train)</b><br>Day: %{x:g}<br>Height: %{y:.2f} cm<extra></extra>",
        )
    )

    # 3. Plot validation observations
    if split_data["has_validation"] and val_d.size > 0:
        fig.add_trace(
            go.Scatter(
                x=val_d,
                y=val_h,
                mode="markers",
                name="Validation Observations",
                marker=dict(color="#10b981", size=10, symbol="diamond", line=dict(width=1.5, color="#065f46")),
                hovertemplate="<b>Observed (Validation)</b><br>Day: %{x:g}<br>Height: %{y:.2f} cm<extra></extra>",
            )
        )

    # 4. Target day vertical reference line (placed cleanly at the bottom-left of the line)
    fig.add_vline(
        x=float(target_day),
        line_width=1.3,
        line_dash="dot",
        line_color="#9ca3af",
        annotation_text=f"Target Day {target_day:g}",
        annotation_position="bottom left",
        annotation_font=dict(size=11, color="#d1d5db"),
    )

    # 5. Highlight target-day prediction star with a clean offset callout badge
    if best_model_name and best_model_name in full_models:
        safeguard = full_models[best_model_name].get("safeguard", {})
        pred_val = safeguard.get("predicted_height", np.nan)
        if safeguard.get("is_valid_prediction") and np.isfinite(pred_val):
            max_plotted_y = max(max_plotted_y, float(pred_val))
            fig.add_trace(
                go.Scatter(
                    x=[float(target_day)],
                    y=[float(pred_val)],
                    mode="markers",
                    name=f"Day-{target_day:g} Prediction ({best_model_name})",
                    marker=dict(color="#f43f5e", size=14, symbol="star", line=dict(width=1.2, color="#ffffff")),
                    hovertemplate=(
                        f"<b>Day-{target_day:g} Estimate ({best_model_name})</b><br>"
                        f"Day: {target_day:g}<br>Height: {pred_val:.2f} cm<extra></extra>"
                    ),
                )
            )
            fig.add_annotation(
                x=float(target_day),
                y=float(pred_val),
                text=f"<b>{pred_val:.1f} cm</b>",
                showarrow=True,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=1.2,
                arrowcolor="#f43f5e",
                ax=-52,
                ay=-22,
                bgcolor="rgba(17, 24, 39, 0.85)",
                bordercolor="#f43f5e",
                borderwidth=1,
                borderpad=4,
                font=dict(color="#ffffff", size=12),
            )

    fig.update_layout(
        title=dict(
            text=f"{crop_name}: Observed Growth vs. Fitted Numerical Curves",
            y=0.96,
            x=0.0,
            xanchor="left",
        ),
        xaxis=dict(
            title="Days After Sowing / Transplanting (d)",
            range=[min_d, max_d],
        ),
        yaxis=dict(
            title="Plant Height (cm)",
            range=[0, max_plotted_y * 1.18],
        ),
        template="plotly_white",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        ),
        margin=dict(l=50, r=30, t=110, b=50),
        height=510,
    )

    return fig


def plot_residuals(crop_name, days, full_models, selected_models=None):
    """
    Create an interactive residual plot (Observed - Predicted) across observation days.
    """
    fig = go.Figure()
    d = np.asarray(days, dtype=float)

    for model_name, model_info in full_models.items():
        if selected_models is not None and model_name not in selected_models:
            continue

        residuals = model_info.get("residuals")
        if residuals is None:
            continue

        color = _get_model_color(model_name)
        fig.add_trace(
            go.Scatter(
                x=d,
                y=residuals,
                mode="lines+markers",
                name=model_name,
                line=dict(color=color, width=2),
                marker=dict(size=7),
                hovertemplate=f"<b>{model_name}</b><br>Day: %{{x:g}}<br>Residual: %{{y:+.2f}} cm<extra></extra>",
            )
        )

    fig.add_hline(y=0.0, line_width=1.5, line_dash="dash", line_color="#6b7280")

    fig.update_layout(
        title=dict(
            text=f"{crop_name}: Residual Analysis (Observed − Predicted)",
            y=0.96,
            x=0.0,
            xanchor="left",
        ),
        xaxis_title="Days After Sowing / Transplanting (d)",
        yaxis_title="Residual Error (cm)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        ),
        margin=dict(l=50, r=30, t=105, b=50),
        height=420,
    )

    return fig