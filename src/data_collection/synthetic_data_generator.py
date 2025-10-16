"""
Synthetic Data Generator

Generates large synthetic datasets matching the expected schema for
lap time prediction and tire degradation models. Intended for demo
and offline/production-preview usage without external data sources.
"""

import os
from typing import Tuple

import numpy as np
import pandas as pd


TIRE_MAP = {"SOFT": 1, "MEDIUM": 2, "HARD": 3}


def generate_synthetic_training_data(num_samples: int = 100_000, random_state: int = 42) -> pd.DataFrame:
    """Generate a large synthetic dataset with realistic relationships.

    The output includes all feature columns used by `LapTimePredictor`
    and a `target_lap_time` consistent with a base lap time plus effects.
    """
    rng = np.random.default_rng(random_state)

    tire_compound_encoded = rng.choice([1, 2, 3], size=num_samples, p=[0.4, 0.4, 0.2])
    tire_age = rng.integers(1, 40, size=num_samples)
    track_position = rng.integers(1, 20, size=num_samples)
    fuel_effect = 1.0 - rng.random(num_samples) * 0.2  # 0.8 - 1.0
    drs_effect = np.where(track_position > 1, rng.choice([0.0, -0.2], size=num_samples, p=[0.7, 0.3]), 0.0)

    # Base lap times by compound
    base_time = (
        (tire_compound_encoded == 1) * 90.0
        + (tire_compound_encoded == 2) * 91.0
        + (tire_compound_encoded == 3) * 92.0
    )

    # Degradation increases with age and is steeper for softer compounds
    degradation_rate = (
        (tire_compound_encoded == 1) * 0.12
        + (tire_compound_encoded == 2) * 0.08
        + (tire_compound_encoded == 3) * 0.06
    )
    tire_degradation = degradation_rate * tire_age + rng.normal(0, 0.03, size=num_samples)

    # Fuel load effect reduces time slowly over stint
    fuel_load_effect = (1.0 - fuel_effect) * 1.0  # up to ~0.2s

    # Track position effect: slight advantage at front, small penalty in traffic
    position_effect = np.where(track_position <= 3, -0.1, np.where(track_position <= 10, 0.0, 0.05))

    # Lap time delta as small AR(1)-like noise
    lap_time_delta = rng.normal(0, 0.3, size=num_samples)

    total_effect = fuel_load_effect + position_effect + drs_effect

    lap_time_seconds = base_time + tire_degradation + total_effect + rng.normal(0, 0.6, size=num_samples)

    df = pd.DataFrame({
        "tire_compound_encoded": tire_compound_encoded,
        "tire_age": tire_age,
        "fuel_effect": fuel_effect,
        "track_position": track_position,
        "lap_time_delta": lap_time_delta,
        "tire_degradation": tire_degradation,
        "fuel_load_effect": fuel_load_effect,
        "position_effect": position_effect,
        "drs_effect": drs_effect,
        "total_effect": total_effect,
        "lap_time_seconds": lap_time_seconds,
    })

    # Create target as next lap time proxy
    df["target_lap_time"] = df["lap_time_seconds"].shift(-1)
    df = df.iloc[:-1].reset_index(drop=True)

    return df


def save_synthetic_training_data(df: pd.DataFrame, filename: str = "data/processed/training_data.csv") -> str:
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    df.to_csv(filename, index=False)
    return filename


def build_and_save(num_samples: int = 100_000) -> Tuple[pd.DataFrame, str]:
    df = generate_synthetic_training_data(num_samples=num_samples)
    path = save_synthetic_training_data(df)
    return df, path


