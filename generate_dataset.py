import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)


def generate_synthetic_clean():
    days = np.arange(5, 55, 5)
    rows = []

    # Maize: Exponential h(d) = 8.0 * exp(0.048 * d)
    for d in days:
        rows.append({"crop": "Maize", "day": d, "height_cm": round(8.0 * np.exp(0.048 * d), 4)})

    # Rice: Logarithmic h(d) = -35.0 + 34.5 * ln(d)
    for d in days:
        rows.append({"crop": "Rice", "day": d, "height_cm": round(-35.0 + 34.5 * np.log(d), 4)})

    # Wheat: Quadratic h(d) = 3.5 + 1.45 * d - 0.008 * d^2
    for d in days:
        rows.append({"crop": "Wheat", "day": d, "height_cm": round(3.5 + 1.45 * d - 0.008 * (d ** 2), 4)})

    pd.DataFrame(rows).to_csv("data/synthetic_clean.csv", index=False)


def generate_synthetic_noisy():
    rng = np.random.default_rng(42)
    days = np.arange(5, 55, 5)
    rows = []

    for d in days:
        maize_h = 8.0 * np.exp(0.048 * d) + rng.normal(0, 2.5)
        rice_h = -35.0 + 34.5 * np.log(d) + rng.normal(0, 1.5)
        wheat_h = 3.5 + 1.45 * d - 0.008 * (d ** 2) + rng.normal(0, 1.2)

        rows.append({"crop": "Maize", "day": int(d), "height_cm": round(max(1.0, maize_h), 2)})
        rows.append({"crop": "Rice", "day": int(d), "height_cm": round(max(1.0, rice_h), 2)})
        rows.append({"crop": "Wheat", "day": int(d), "height_cm": round(max(1.0, wheat_h), 2)})

    pd.DataFrame(rows).to_csv("data/synthetic_noisy.csv", index=False)


def generate_real_crop_growth():
    # Representative field-trial plant height (cm) observations across 10-60 days
    data = [
        # Maize (vegetative surge reaching ~215 cm by Day 60)
        ("Maize", 10, 18.5), ("Maize", 15, 31.0), ("Maize", 20, 48.2),
        ("Maize", 25, 70.5), ("Maize", 30, 96.4), ("Maize", 35, 124.0),
        ("Maize", 40, 151.8), ("Maize", 45, 176.5), ("Maize", 50, 195.2),
        ("Maize", 55, 207.8), ("Maize", 60, 215.4),
        # Rice (tillering & stem elongation tapering around ~106 cm)
        ("Rice", 10, 24.0), ("Rice", 15, 36.8), ("Rice", 20, 49.5),
        ("Rice", 25, 61.2), ("Rice", 30, 72.0), ("Rice", 35, 81.4),
        ("Rice", 40, 89.6), ("Rice", 45, 96.1), ("Rice", 50, 101.0),
        ("Rice", 55, 104.2), ("Rice", 60, 106.5),
        # Wheat (steady jointing & heading plateauing near ~92 cm)
        ("Wheat", 10, 14.2), ("Wheat", 15, 22.6), ("Wheat", 20, 32.4),
        ("Wheat", 25, 43.1), ("Wheat", 30, 54.0), ("Wheat", 35, 64.5),
        ("Wheat", 40, 73.8), ("Wheat", 45, 81.4), ("Wheat", 50, 86.9),
        ("Wheat", 55, 90.2), ("Wheat", 60, 92.1),
    ]
    df = pd.DataFrame(data, columns=["crop", "day", "height_cm"])
    df.to_csv("data/real_crop_growth.csv", index=False)


def generate_edge_cases():
    rows = [
        # Valid rows mixed with dirty inputs
        {"crop": "DirtyMaize", "day": 10, "height_cm": 22.0},
        {"crop": "DirtyMaize", "day": 20, "height_cm": 49.5},
        {"crop": "DirtyMaize", "day": 30, "height_cm": 95.0},
        {"crop": "DirtyMaize", "day": 40, "height_cm": 150.0},
        {"crop": "DirtyMaize", "day": 0, "height_cm": 5.0},        # Invalid for ln(d)
        {"crop": "DirtyMaize", "day": -5, "height_cm": 2.0},       # Negative day
        {"crop": "DirtyMaize", "day": 25, "height_cm": -10.0},     # Negative height
        {"crop": "DirtyMaize", "day": 35, "height_cm": "N/A"},     # Non-numeric
        {"crop": "DirtyMaize", "day": None, "height_cm": 60.0},    # Missing day
        # Insufficient distinct points for polynomial/rank check
        {"crop": "SingularCrop", "day": 10, "height_cm": 15.0},
        {"crop": "SingularCrop", "day": 10, "height_cm": 15.5},    # Duplicate day
        # Short observation window to test Day-60 extrapolation warning
        {"crop": "EarlyWindowRice", "day": 5, "height_cm": 17.5},
        {"crop": "EarlyWindowRice", "day": 10, "height_cm": 32.0},
        {"crop": "EarlyWindowRice", "day": 15, "height_cm": 46.2},
        {"crop": "EarlyWindowRice", "day": 20, "height_cm": 59.0},
    ]
    pd.DataFrame(rows).to_csv("data/edge_cases.csv", index=False)


if __name__ == "__main__":
    generate_synthetic_clean()
    generate_synthetic_noisy()
    generate_real_crop_growth()
    generate_edge_cases()
    print("Generated 4 datasets inside data/ successfully.")