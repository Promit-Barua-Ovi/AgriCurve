import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"crop", "day", "height_cm"}


def load_and_validate_csv(file_source):
    """
    Load a CSV path or uploaded file object, clean invalid rows,
    and return a dictionary mapping each crop to its cleaned DataFrame
    along with a list of data-cleaning warning messages.
    """
    df = pd.read_csv(file_source)
    df.columns = [c.strip().lower() for c in df.columns]

    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    warnings = []
    initial_count = len(df)

    # 1. Strip blank crop names and coerce numeric columns
    df["crop"] = df["crop"].astype(str).str.strip()
    df = df[df["crop"].ne("") & df["crop"].ne("nan") & df["crop"].ne("None")]

    df["day"] = pd.to_numeric(df["day"], errors="coerce")
    df["height_cm"] = pd.to_numeric(df["height_cm"], errors="coerce")

    # 2. Remove NaN and infinite values
    finite_mask = np.isfinite(df["day"]) & np.isfinite(df["height_cm"])
    dropped_non_finite = int((~finite_mask).sum())
    if dropped_non_finite > 0:
        warnings.append(f"Removed {dropped_non_finite} row(s) with missing, non-numeric, or infinite values.")
    df = df[finite_mask].copy()

    # 3. Domain check: require day > 0 and height_cm > 0 for log-based models
    positive_mask = (df["day"] > 0) & (df["height_cm"] > 0)
    dropped_non_positive = int((~positive_mask).sum())
    if dropped_non_positive > 0:
        warnings.append(
            f"Removed {dropped_non_positive} row(s) with day <= 0 or height_cm <= 0 "
            "(required for logarithmic and power-law transformations)."
        )
    df = df[positive_mask].copy()

    if df.empty:
        raise ValueError("No valid positive numeric observations remain after cleaning.")

    # 4. Group by crop, average duplicate days if present, and sort chronologically
    crop_datasets = {}
    for crop_name, group in df.groupby("crop", sort=True):
        if group["day"].duplicated().any():
            warnings.append(f"[{crop_name}] Duplicate day entries detected; averaged heights per day.")
            group = group.groupby("day", as_index=False)["height_cm"].mean()
        else:
            group = group[["day", "height_cm"]].copy()

        group = group.sort_values("day").reset_index(drop=True)
        crop_datasets[crop_name] = group

    return crop_datasets, warnings


if __name__ == "__main__":
    crops, warns = load_and_validate_csv("data/edge_cases.csv")
    print("Warnings:")
    for w in warns:
        print(" -", w)
    print("\nCleaned Crops:")
    for name, data in crops.items():
        print(f"\n{name} ({len(data)} distinct days):")
        print(data.to_string(index=False))