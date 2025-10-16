"""
Configuration file for AI Race Engineer

This file contains configuration settings for the AI Race Engineer system.
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"

# Data paths
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FASTF1_CACHE_DIR = RAW_DATA_DIR / "fastf1_cache"
ERGAST_DATA_DIR = RAW_DATA_DIR / "ergast"

# Model paths
LAP_TIME_MODEL_PATH = MODELS_DIR / "lap_time_predictor.pkl"
TIRE_DEGRADATION_MODEL_PATH = MODELS_DIR / "tire_degradation_model.pkl"

# Results paths
OPTIMIZATION_RESULTS_PATH = RESULTS_DIR / "optimization_results.pkl"
ANALYSIS_REPORT_PATH = RESULTS_DIR / "analysis_report.md"

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = LOGS_DIR / "ai_race_engineer.log"

# FastF1 configuration
FASTF1_CACHE_ENABLED = True
FASTF1_CACHE_SIZE = 500  # MB

# Ergast API configuration
ERGAST_BASE_URL = "http://ergast.com/api/f1"
ERGAST_RATE_LIMIT = 0.25  # seconds between requests

# ML model configuration
DEFAULT_ALGORITHM = "xgboost"
CROSS_VALIDATION_FOLDS = 5
TEST_SIZE = 0.2

# Simulation configuration
DEFAULT_SIMULATIONS = 1000
MAX_PIT_STOPS = 3
PIT_LANE_LOSS = 20.0  # seconds

# Dashboard configuration
DASHBOARD_TITLE = "AI Race Engineer"
DASHBOARD_ICON = "🏎️"
DASHBOARD_LAYOUT = "wide"

# Tire compound mapping
TIRE_COMPOUNDS = {
    "SOFT": 1,
    "MEDIUM": 2,
    "HARD": 3,
    "INTERMEDIATE": 4,
    "WET": 5
}

# Weather conditions
WEATHER_CONDITIONS = {
    "DRY": 0,
    "CLOUDY": 1,
    "RAIN": 2,
    "HEAVY_RAIN": 3
}

# Default tire performance characteristics
TIRE_PERFORMANCE = {
    "SOFT": {
        "base_lap_time": 90.0,
        "degradation_rate": 0.1,
        "max_laps": 25
    },
    "MEDIUM": {
        "base_lap_time": 91.0,
        "degradation_rate": 0.08,
        "max_laps": 35
    },
    "HARD": {
        "base_lap_time": 92.0,
        "degradation_rate": 0.06,
        "max_laps": 50
    },
    "INTERMEDIATE": {
        "base_lap_time": 95.0,
        "degradation_rate": 0.12,
        "max_laps": 20
    },
    "WET": {
        "base_lap_time": 100.0,
        "degradation_rate": 0.15,
        "max_laps": 15
    }
}

# Feature columns for ML models
LAP_TIME_FEATURES = [
    "tire_compound_encoded",
    "tire_age",
    "fuel_effect",
    "track_position",
    "lap_time_delta",
    "tire_degradation",
    "fuel_load_effect",
    "position_effect",
    "drs_effect",
    "total_effect"
]

TIRE_DEGRADATION_FEATURES = [
    "tire_age",
    "tire_compound_encoded",
    "tire_age_squared",
    "tire_age_cubed",
    "compound_age_interaction",
    "weather_effect",
    "track_temp"
]

# Model parameters
MODEL_PARAMS = {
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42
    },
    "xgboost": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42
    },
    "lightgbm": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42
    }
}

# Hyperparameter optimization
HYPERPARAMETER_GRIDS = {
    "random_forest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [5, 10, 15],
        "min_samples_split": [2, 5, 10]
    },
    "xgboost": {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 6, 9],
        "learning_rate": [0.05, 0.1, 0.2]
    },
    "lightgbm": {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 6, 9],
        "learning_rate": [0.05, 0.1, 0.2]
    }
}

# Dashboard pages
DASHBOARD_PAGES = [
    "🏠 Home",
    "📊 Data Collection",
    "🤖 ML Models",
    "🎯 Strategy Optimization",
    "📈 Analysis",
    "⚙️ Settings"
]

# Sample data configuration
SAMPLE_DATA_SIZE = 1000
SAMPLE_RACES = [
    (2023, "Monaco"),
    (2023, "Silverstone"),
    (2023, "Spa"),
    (2023, "Monza"),
    (2023, "Suzuka")
]

# Visualization settings
PLOT_STYLE = "seaborn"
FIGURE_SIZE = (10, 6)
DPI = 300
COLOR_PALETTE = "viridis"

# Export settings
EXPORT_FORMATS = ["csv", "json", "pickle"]
DEFAULT_EXPORT_FORMAT = "csv"

# Performance settings
MAX_MEMORY_USAGE = 8  # GB
TIMEOUT_SECONDS = 120
PARALLEL_PROCESSING = True
MAX_WORKERS = 4

# Security settings
API_KEY_REQUIRED = False
RATE_LIMITING_ENABLED = True
CORS_ENABLED = True

# Development settings
DEBUG_MODE = False
VERBOSE_LOGGING = False
AUTO_SAVE_MODELS = True
CACHE_ENABLED = True

# Create directories if they don't exist
def create_directories():
    """Create necessary directories."""
    directories = [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        FASTF1_CACHE_DIR,
        ERGAST_DATA_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        LOGS_DIR
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

# Initialize directories
create_directories()
