import numpy as np
import pandas as pd

try:
    from models import fit_all_models
except ImportError:
    from src.models import fit_all_models


def compute_error_metrics(y_true, y_pred):
    """
    Compute SSE, RMSE, MAE, and R² in original height units (cm).

    Args:
        y_true (array-like): Observed plant heights.
        y_pred (array-like): Predicted plant heights in original units.

    Returns:
        dict: {"SSE": float, "RMSE": float, "MAE": float, "R2": float}
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    if y_t.shape != y_p.shape or y_t.ndim != 1 or y_t.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length.")

    if not (np.all(np.isfinite(y_t)) and np.all(np.isfinite(y_p))):
        return {"SSE": np.nan, "RMSE": np.nan, "MAE": np.nan, "R2": np.nan}

    residuals = y_t - y_p
    sse = float(np.sum(residuals ** 2))
    rmse = float(np.sqrt(sse / y_t.size))
    mae = float(np.mean(np.abs(residuals)))

    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    if ss_tot <= 1e-15:
        r2 = np.nan
    else:
        r2 = float(1.0 - (sse / ss_tot))

    return {
        "SSE": sse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }


def train_validation_split(days, heights, val_ratio=0.2, min_train_points=3):
    """
    Chronologically hold out the latest observations for validation while ensuring
    enough training points remain to fit candidate models.

    Args:
        days (array-like): Sorted observation days.
        heights (array-like): Corresponding plant heights.
        val_ratio (float): Fraction of latest observations to reserve for validation (0.0 to 0.5).
        min_train_points (int): Minimum points kept in the training set.

    Returns:
        dict: {
            "train_days": np.ndarray,
            "train_heights": np.ndarray,
            "val_days": np.ndarray,
            "val_heights": np.ndarray,
            "has_validation": bool,
        }
    """
    d = np.asarray(days, dtype=float)
    h = np.asarray(heights, dtype=float)

    order = np.argsort(d)
    d = d[order]
    h = h[order]

    n = d.size
    if val_ratio <= 0 or n <= min_train_points:
        return {
            "train_days": d,
            "train_heights": h,
            "val_days": np.array([], dtype=float),
            "val_heights": np.array([], dtype=float),
            "has_validation": False,
        }

    n_val = max(1, int(round(n * val_ratio)))
    if n - n_val < min_train_points:
        n_val = max(0, n - min_train_points)

    if n_val == 0:
        return {
            "train_days": d,
            "train_heights": h,
            "val_days": np.array([], dtype=float),
            "val_heights": np.array([], dtype=float),
            "has_validation": False,
        }

    split_idx = n - n_val
    return {
        "train_days": d[:split_idx],
        "train_heights": h[:split_idx],
        "val_days": d[split_idx:],
        "val_heights": h[split_idx:],
        "has_validation": True,
    }


def evaluate_prediction_safeguards(
    model_info,
    observed_days,
    target_day=60.0,
    train_days=None,
):
    """
    Predict height at target_day and check Slide 8 numerical safeguards:
      1. Extrapolation warning if target_day is outside observed_days [min, max].
      2. Reject non-finite (NaN/inf) predicted heights.
      3. Reject negative predicted heights (physically invalid).
      4. Warn if polynomial extrapolation bends downward relative to last observed day.

    Returns:
        dict: {
            "predicted_height": float or np.nan,
            "is_valid_prediction": bool,
            "is_extrapolation": bool,
            "warnings": list[str],
        }
    """
    obs_d = np.asarray(observed_days, dtype=float)
    min_obs_day = float(np.min(obs_d))
    max_obs_day = float(np.max(obs_d))
    target_day = float(target_day)

    warnings = []
    is_extrapolation = bool(target_day < min_obs_day or target_day > max_obs_day)

    if target_day > max_obs_day:
        warnings.append(
            f"Extrapolation warning: Day {target_day:g} is beyond the latest observed day "
            f"(Day {max_obs_day:g})."
        )
    elif target_day < min_obs_day:
        warnings.append(
            f"Extrapolation warning: Day {target_day:g} precedes the earliest observed day "
            f"(Day {min_obs_day:g})."
        )

    raw_pred = float(model_info["predict"](target_day))

    if not np.isfinite(raw_pred):
        warnings.append(
            f"Invalid prediction rejected: non-finite height ({raw_pred}) at Day {target_day:g}."
        )
        return {
            "predicted_height": np.nan,
            "is_valid_prediction": False,
            "is_extrapolation": is_extrapolation,
            "warnings": warnings,
        }

    if raw_pred < 0:
        warnings.append(
            f"Invalid prediction rejected: negative height ({raw_pred:.2f} cm) at Day {target_day:g}."
        )
        return {
            "predicted_height": np.nan,
            "is_valid_prediction": False,
            "is_extrapolation": is_extrapolation,
            "warnings": warnings,
        }

    # Check if extrapolated prediction drops below the curve's height at max observed day
    if target_day > max_obs_day:
        pred_at_max = float(model_info["predict"](max_obs_day))
        if np.isfinite(pred_at_max) and raw_pred < pred_at_max:
            warnings.append(
                f"Biological trend warning: predicted height decreases from {pred_at_max:.2f} cm "
                f"(Day {max_obs_day:g}) to {raw_pred:.2f} cm (Day {target_day:g})."
            )

    return {
        "predicted_height": raw_pred,
        "is_valid_prediction": True,
        "is_extrapolation": is_extrapolation,
        "warnings": warnings,
    }


def evaluate_crop_models(
    days,
    heights,
    poly_degree=2,
    val_ratio=0.2,
    target_day=60.0,
):
    """
    End-to-end evaluation pipeline for a single crop:
      1. Splits data chronologically into train and validation subsets.
      2. Fits all 5 candidate models on the training subset.
      3. Evaluates Train and Validation metrics (RMSE, MAE, R², SSE) in original cm units.
      4. Refits on full observed data for final Day-N prediction & safeguard checks.
      5. Ranks valid models by Validation RMSE (falling back to Train RMSE if no validation set).

    Returns:
        dict: {
            "split": dict,
            "summary_df": pd.DataFrame,
            "full_models": dict,
            "model_errors": dict,
            "best_model_name": str or None,
        }
    """
    min_train = max(3, poly_degree + 1)
    split = train_validation_split(
        days, heights, val_ratio=val_ratio, min_train_points=min_train
    )

    train_models, train_errors = fit_all_models(
        split["train_days"], split["train_heights"], poly_degree=poly_degree
    )
    full_models, full_errors = fit_all_models(
        days, heights, poly_degree=poly_degree
    )

    combined_errors = {**train_errors, **full_errors}
    rows = []

    for model_name, full_info in full_models.items():
        # Use train-fitted model for unbiased train/val error evaluation when available
        eval_model = train_models.get(model_name, full_info)

        train_pred = eval_model["predict"](split["train_days"])
        train_metrics = compute_error_metrics(split["train_heights"], train_pred)

        if split["has_validation"]:
            val_pred = eval_model["predict"](split["val_days"])
            val_metrics = compute_error_metrics(split["val_heights"], val_pred)
        else:
            val_metrics = {"SSE": np.nan, "RMSE": np.nan, "MAE": np.nan, "R2": np.nan}

        # Compute full-dataset residuals for plotting
        full_pred = full_info["predict"](days)
        full_metrics = compute_error_metrics(heights, full_pred)
        full_info["residuals"] = np.asarray(heights, dtype=float) - np.asarray(full_pred, dtype=float)
        full_info["fitted_values"] = np.asarray(full_pred, dtype=float)

        safeguard = evaluate_prediction_safeguards(
            full_info,
            observed_days=days,
            target_day=target_day,
            train_days=split["train_days"],
        )
        full_info["safeguard"] = safeguard

        rows.append(
            {
                "Model": model_name,
                "Equation": full_info["equation"],
                "Train RMSE": train_metrics["RMSE"],
                "Val RMSE": val_metrics["RMSE"],
                "Val MAE": val_metrics["MAE"],
                "Val R²": val_metrics["R2"],
                "Full RMSE": full_metrics["RMSE"],
                "Full R²": full_metrics["R2"],
                "Full SSE": full_metrics["SSE"],
                f"Day-{target_day:g} Pred (cm)": safeguard["predicted_height"],
                "Valid Pred": safeguard["is_valid_prediction"],
                "Warnings": "; ".join(safeguard["warnings"]) if safeguard["warnings"] else "OK",
            }
        )

    summary_df = pd.DataFrame(rows)
    best_model_name = None

    if not summary_df.empty:
        sort_col = "Val RMSE" if split["has_validation"] and summary_df["Val RMSE"].notna().any() else "Full RMSE"
        summary_df = summary_df.sort_values(by=sort_col, ascending=True, na_position="last").reset_index(drop=True)
        valid_candidates = summary_df[summary_df["Valid Pred"]]
        if not valid_candidates.empty:
            best_model_name = str(valid_candidates.iloc[0]["Model"])
        else:
            best_model_name = str(summary_df.iloc[0]["Model"])

    return {
        "split": split,
        "summary_df": summary_df,
        "full_models": full_models,
        "model_errors": combined_errors,
        "best_model_name": best_model_name,
    }


if __name__ == "__main__":
    from pathlib import Path
    from data_loader import load_and_validate_csv

    noisy_path = Path(__file__).resolve().parent.parent / "data" / "synthetic_noisy.csv"
    crops, _ = load_and_validate_csv(noisy_path)

    for crop_name, df in crops.items():
        res = evaluate_crop_models(
            df["day"].to_numpy(),
            df["height_cm"].to_numpy(),
            poly_degree=2,
            val_ratio=0.2,
            target_day=60,
        )
        print(f"\n==================== {crop_name} (Best: {res['best_model_name']}) ====================")
        cols = ["Model", "Train RMSE", "Val RMSE", "Val R²", "Full RMSE", "Day-60 Pred (cm)", "Warnings"]
        print(res["summary_df"][cols].round(4).to_string(index=False))