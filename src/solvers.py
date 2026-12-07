import numpy as np


class SingularMatrixError(ValueError):
    """Raised when the normal-equation matrix is singular or rank-deficient."""


def build_vandermonde_matrix(x, degree):
    """
    Build the Vandermonde design matrix A of shape (n, degree + 1),
    where column j contains x^j for j = 0, 1, ..., degree.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("Input array x must be 1-dimensional.")
    if degree < 0:
        raise ValueError("Polynomial degree must be non-negative.")

    n = x.shape[0]
    A = np.ones((n, degree + 1), dtype=float)
    for j in range(1, degree + 1):
        A[:, j] = A[:, j - 1] * x
    return A


def check_fitting_safeguards(x, y, degree, tol=1e-12):
    """
    Validate input arrays, distinct x-values, and matrix rank before solving
    the least-squares normal equations.

    Returns:
        tuple: (A, ATA, ATy, rank)
    Raises:
        ValueError or SingularMatrixError if safeguards fail.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1D arrays of equal length.")

    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Input x and y must contain only finite numeric values.")

    required_points = degree + 1
    if x.shape[0] < required_points:
        raise ValueError(
            f"Degree-{degree} fit requires at least {required_points} observations, "
            f"but received {x.shape[0]}."
        )

    distinct_x = np.unique(np.round(x, decimals=12)).size
    if distinct_x < required_points:
        raise SingularMatrixError(
            f"Degree-{degree} fit requires at least {required_points} distinct day values, "
            f"but found {distinct_x}."
        )

    A = build_vandermonde_matrix(x, degree)
    rank = int(np.linalg.matrix_rank(A, tol=tol))
    if rank < required_points:
        raise SingularMatrixError(
            f"Design matrix is rank-deficient (rank={rank} < {required_points}); "
            "cannot uniquely solve normal equations."
        )

    ATA = A.T @ A
    ATy = A.T @ y

    ata_rank = int(np.linalg.matrix_rank(ATA, tol=tol))
    if ata_rank < required_points:
        raise SingularMatrixError(
            f"Normal matrix A^T A is singular or ill-conditioned (rank={ata_rank} < {required_points})."
        )

    return A, ATA, ATy, rank


def gaussian_elimination_partial_pivoting(M, b, pivot_tol=1e-12):
    """
    Solve the linear system M * c = b using Gaussian elimination with partial pivoting
    and back-substitution.

    Args:
        M (np.ndarray): Square coefficient matrix of shape (k, k).
        b (np.ndarray): Right-hand side vector of shape (k,).
        pivot_tol (float): Minimum acceptable pivot magnitude before flagging singularity.

    Returns:
        np.ndarray: Solution vector c of shape (k,).
    """
    M = np.array(M, dtype=float, copy=True)
    b = np.array(b, dtype=float, copy=True)

    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("Coefficient matrix M must be square.")
    if b.ndim != 1 or b.shape[0] != M.shape[0]:
        raise ValueError("Vector b must match the row dimension of M.")

    k = M.shape[0]
    # Augmented matrix [M | b]
    aug = np.hstack([M, b.reshape(-1, 1)])

    # Forward elimination with partial pivoting
    for col in range(k):
        pivot_row = col + int(np.argmax(np.abs(aug[col:, col])))
        pivot_val = abs(aug[pivot_row, col])

        if pivot_val < pivot_tol:
            raise SingularMatrixError(
                f"Zero or near-zero pivot ({pivot_val:.3e}) encountered at column {col}."
            )

        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]

        pivot = aug[col, col]
        for row in range(col + 1, k):
            factor = aug[row, col] / pivot
            aug[row, col:] -= factor * aug[col, col:]

    # Back-substitution
    c = np.zeros(k, dtype=float)
    for row in range(k - 1, -1, -1):
        diag = aug[row, row]
        if abs(diag) < pivot_tol:
            raise SingularMatrixError(f"Zero diagonal element at index {row} during back-substitution.")
        rhs = aug[row, k] - np.dot(aug[row, row + 1 : k], c[row + 1 : k])
        c[row] = rhs / diag

    return c


def solve_least_squares_polynomial(x, y, degree):
    """
    Fit a polynomial h(x) = c_0 + c_1*x + ... + c_m*x^m using normal equations
    and Gaussian elimination with partial pivoting.

    Returns:
        dict: {
            "coeffs": np.ndarray ([c_0, c_1, ..., c_m]),
            "rank": int,
            "condition_number": float,
        }
    """
    _, ATA, ATy, rank = check_fitting_safeguards(x, y, degree)
    coeffs = gaussian_elimination_partial_pivoting(ATA, ATy)
    cond_num = float(np.linalg.cond(ATA))

    return {
        "coeffs": coeffs,
        "rank": rank,
        "condition_number": cond_num,
    }


def evaluate_polynomial(coeffs, x):
    """
    Evaluate h(x) = c_0 + c_1*x + ... + c_m*x^m using Horner's method.
    """
    x_arr = np.asarray(x, dtype=float)
    result = np.zeros_like(x_arr, dtype=float)
    for coeff in reversed(coeffs):
        result = result * x_arr + coeff
    return float(result) if np.ndim(x) == 0 else result


def fit_linear(days, heights):
    """
    Fit Linear model: h(d) = a + b*d
    Returns standardized model dictionary.
    """
    fit_info = solve_least_squares_polynomial(days, heights, degree=1)
    a, b = fit_info["coeffs"]

    return {
        "model_name": "Linear",
        "degree": 1,
        "params": {"a": float(a), "b": float(b)},
        "coeffs": fit_info["coeffs"],
        "equation": f"h(d) = {a:.4f} + {b:.4f}d",
        "rank": fit_info["rank"],
        "condition_number": fit_info["condition_number"],
        "predict": lambda d, c=fit_info["coeffs"]: evaluate_polynomial(c, d),
    }


def fit_polynomial(days, heights, degree=2):
    """
    Fit Polynomial model of degree m: h(d) = a_0 + a_1*d + ... + a_m*d^m
    Returns standardized model dictionary.
    """
    if degree < 1:
        raise ValueError("Polynomial degree m must be >= 1.")

    fit_info = solve_least_squares_polynomial(days, heights, degree=degree)
    coeffs = fit_info["coeffs"]

    terms = [f"{coeffs[0]:.4f}"]
    for power in range(1, degree + 1):
        c = coeffs[power]
        sign = "+" if c >= 0 else "-"
        var_part = "d" if power == 1 else f"d^{power}"
        terms.append(f"{sign} {abs(c):.4f}{var_part}")

    return {
        "model_name": f"Polynomial (m={degree})",
        "degree": degree,
        "params": {f"a_{i}": float(c) for i, c in enumerate(coeffs)},
        "coeffs": coeffs,
        "equation": "h(d) = " + " ".join(terms),
        "rank": fit_info["rank"],
        "condition_number": fit_info["condition_number"],
        "predict": lambda d, c=coeffs: evaluate_polynomial(c, d),
    }


if __name__ == "__main__":
    from pathlib import Path
    from data_loader import load_and_validate_csv

    clean_path = Path(__file__).resolve().parent.parent / "data" / "synthetic_clean.csv"
    crops, _ = load_and_validate_csv(clean_path)

    wheat_df = crops["Wheat"]
    d = wheat_df["day"].to_numpy()
    h = wheat_df["height_cm"].to_numpy()

    poly_model = fit_polynomial(d, h, degree=2)
    np_coeffs = np.polyfit(d, h, deg=2)[::-1]  # reverse to [a_0, a_1, a_2]

    print("Fitted Wheat Quadratic:", poly_model["equation"])
    print("Custom Solver Coeffs :", poly_model["coeffs"])
    print("NumPy polyfit Coeffs :", np_coeffs)
    print("Max Abs Difference   :", np.max(np.abs(poly_model["coeffs"] - np_coeffs)))
    print("Day-60 Prediction    :", round(poly_model["predict"](60), 4), "cm")