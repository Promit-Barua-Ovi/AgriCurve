import numpy as np

try:
    from solvers import (
        SingularMatrixError,
        evaluate_polynomial,
        fit_linear,
        fit_polynomial,
        solve_least_squares_polynomial,
    )
except ImportError:
    from src.solvers import (
        SingularMatrixError,
        evaluate_polynomial,
        fit_linear,
        fit_polynomial,
        solve_least_squares_polynomial,
    )


def _validate_positive_domain(values, name):
    """Ensure input values are strictly positive and finite before taking ln()."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-dimensional array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite (NaN or inf) values.")
    if np.any(arr <= 0):
        raise ValueError(
            f"All {name} values must be strictly > 0 for logarithmic transformation."
        )
    return arr


def fit_exponential(days, heights):
    """
    Fit Exponential model: h(d) = a * exp(b * d)
    Linearized form: ln(h) = ln(a) + b * d
    """
    d = np.asarray(days, dtype=float)
    h = _validate_positive_domain(heights, "heights")

    ln_h = np.log(h)
    fit_info = solve_least_squares_polynomial(d, ln_h, degree=1)
    ln_a, b = fit_info["coeffs"]
    a = float(np.exp(ln_a))
    b = float(b)

    def predict_fn(x, a_val=a, b_val=b):
        x_arr = np.asarray(x, dtype=float)
        # Guard against overflow on extreme extrapolation
        exponent = np.clip(b_val * x_arr, -700.0, 700.0)
        pred = a_val * np.exp(exponent)
        return float(pred) if np.ndim(x) == 0 else pred

    return {
        "model_name": "Exponential",
        "degree": 1,
        "params": {"a": a, "b": b},
        "coeffs": np.array([a, b], dtype=float),
        "equation": f"h(d) = {a:.4f} * exp({b:.4f}d)",
        "rank": fit_info["rank"],
        "condition_number": fit_info["condition_number"],
        "predict": predict_fn,
    }


def fit_power_law(days, heights):
    """
    Fit Power-law model: h(d) = a * d^b
    Linearized form: ln(h) = ln(a) + b * ln(d)
    """
    d = _validate_positive_domain(days, "days")
    h = _validate_positive_domain(heights, "heights")

    ln_d = np.log(d)
    ln_h = np.log(h)
    fit_info = solve_least_squares_polynomial(ln_d, ln_h, degree=1)
    ln_a, b = fit_info["coeffs"]
    a = float(np.exp(ln_a))
    b = float(b)

    def predict_fn(x, a_val=a, b_val=b):
        x_arr = np.asarray(x, dtype=float)
        if np.any(x_arr <= 0):
            return np.nan if np.ndim(x) == 0 else np.where(x_arr > 0, a_val * np.power(np.maximum(x_arr, 1e-12), b_val), np.nan)
        pred = a_val * np.power(x_arr, b_val)
        return float(pred) if np.ndim(x) == 0 else pred

    return {
        "model_name": "Power-law",
        "degree": 1,
        "params": {"a": a, "b": b},
        "coeffs": np.array([a, b], dtype=float),
        "equation": f"h(d) = {a:.4f} * d^({b:.4f})",
        "rank": fit_info["rank"],
        "condition_number": fit_info["condition_number"],
        "predict": predict_fn,
    }


def fit_logarithmic(days, heights):
    """
    Fit Logarithmic model: h(d) = a + b * ln(d)
    Linearized form: h = a + b * ln(d)
    """
    d = _validate_positive_domain(days, "days")
    h = np.asarray(heights, dtype=float)

    ln_d = np.log(d)
    fit_info = solve_least_squares_polynomial(ln_d, h, degree=1)
    a, b = fit_info["coeffs"]
    a = float(a)
    b = float(b)

    def predict_fn(x, a_val=a, b_val=b):
        x_arr = np.asarray(x, dtype=float)
        if np.any(x_arr <= 0):
            return np.nan if np.ndim(x) == 0 else np.where(x_arr > 0, a_val + b_val * np.log(np.maximum(x_arr, 1e-12)), np.nan)
        pred = a_val + b_val * np.log(x_arr)
        return float(pred) if np.ndim(x) == 0 else pred

    sign = "+" if b >= 0 else "-"
    return {
        "model_name": "Logarithmic",
        "degree": 1,
        "params": {"a": a, "b": b},
        "coeffs": np.array([a, b], dtype=float),
        "equation": f"h(d) = {a:.4f} {sign} {abs(b):.4f} * ln(d)",
        "rank": fit_info["rank"],
        "condition_number": fit_info["condition_number"],
        "predict": predict_fn,
    }


def fit_all_models(days, heights, poly_degree=2):
    """
    Fit all five candidate curve models to a single crop's (days, heights) data.

    Returns:
        tuple: (fitted_models, model_errors)
            - fitted_models (dict): model_name -> model result dictionary
            - model_errors (dict): model_name -> error message for any failed model
    """
    candidates = [
        ("Linear", lambda: fit_linear(days, heights)),
        (f"Polynomial (m={poly_degree})", lambda: fit_polynomial(days, heights, degree=poly_degree)),
        ("Exponential", lambda: fit_exponential(days, heights)),
        ("Power-law", lambda: fit_power_law(days, heights)),
        ("Logarithmic", lambda: fit_logarithmic(days, heights)),
    ]

    fitted_models = {}
    model_errors = {}

    for name, fit_fn in candidates:
        try:
            fitted_models[name] = fit_fn()
        except (ValueError, SingularMatrixError) as exc:
            model_errors[name] = str(exc)

    return fitted_models, model_errors


if __name__ == "__main__":
    from pathlib import Path
    from data_loader import load_and_validate_csv

    clean_path = Path(__file__).resolve().parent.parent / "data" / "synthetic_clean.csv"
    crops, _ = load_and_validate_csv(clean_path)

    for crop_name, df in crops.items():
        d = df["day"].to_numpy()
        h = df["height_cm"].to_numpy()
        models, errors = fit_all_models(d, h, poly_degree=2)

        print(f"\n=== {crop_name} ===")
        for m_name, m_info in models.items():
            pred_60 = m_info["predict"](60)
            print(f"  {m_name:<18} | {m_info['equation']:<38} | Day-60: {pred_60:.2f} cm")
        for m_name, err in errors.items():
            print(f"  {m_name:<18} | FAILED: {err}")