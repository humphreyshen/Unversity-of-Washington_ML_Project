"""
Settings for the daily forecast pipeline (daily_forecast.py).

Two kinds of settings live here:

  1. Run settings: paths, location, report options. Safe to change.
  2. Model-bound constants: derived from the training data in notebook Step 12
     (Candice_Bike_Demand_Model_OpenMeteo.ipynb). Do NOT tweak these by hand;
     recompute them in the notebook whenever the model is retrained.

Secrets (TEAMS_WEBHOOK_URL) are NOT kept here: they go in demo/.env.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent          # demo/
PROJECT_DIR = BASE_DIR.parent                       # Group Project/

# ──────────────────────────────────────────────────────────────
# 1. Run settings
# ──────────────────────────────────────────────────────────────
CONFIG = {
    "model_path": PROJECT_DIR / "final_model" / "bike_demand_model.joblib",   # produced by notebook Step 10
    "expected_xgboost": "2.1.4",                            # version the model was trained with
    # Kaggle Bike Sharing Demand = Washington, D.C. (Capital Bikeshare)
    "latitude": 38.9072,
    "longitude": -77.0369,
    "timezone": "America/New_York",
    # Notebook Step 7/12b: 85% of test days landed within ±15% of the actual daily total
    "range_pct": 0.15,
    "top_k_peaks": 3,
    "output_dir": BASE_DIR / "outputs",
    "log_dir": BASE_DIR / "logs",
    "env_path": BASE_DIR / ".env",                          # holds TEAMS_WEBHOOK_URL
}

# ──────────────────────────────────────────────────────────────
# 2. Model-bound constants (notebook Step 12) — recompute when the model is retrained
# ──────────────────────────────────────────────────────────────
# CALIBRATION assumes Open-Meteo data in km/h and °C, so the API must be asked for these units.
WIND_SPEED_UNIT = "kmh"
TEMPERATURE_UNIT = "celsius"

# API value -> Kaggle scale: kaggle = slope * api + intercept.
# Kaggle temp/atemp are NOT °C (UCI normalised values ×41 / ×50); these lines were fitted on the
# training period by matching Open-Meteo's historical weather to train.csv hour by hour.
CALIBRATION = {
    "temp":      ("temperature_2m",       0.7864,  8.7601),
    "atemp":     ("apparent_temperature", 0.6747, 14.6559),
    "humidity":  ("relative_humidity_2m", 0.8368,  5.4230),
    "windspeed": ("wind_speed_10m",       1.1452,  1.3592),
}

# Min/max of each model input in the training portion (first 80% of train.csv by time),
# on the Kaggle scale. Hard-coded so the daily job does not need train.csv.
TRAIN_RANGES = {
    "temp":      (0.82, 41.0),
    "atemp":     (0.76, 45.455),
    "humidity":  (0.0, 100.0),
    "windspeed": (0.0, 56.9969),
}

# Weather 1–4 rules (thresholds chosen on the training period)
HEAVY_PRECIP_MM, RAIN_PRECIP_MM, DRIZZLE_PRECIP_MM = 7.6, 0.4, 0.1    # mm per hour
OVERCAST_CLOUD_PCT, OVERCAST_HUMIDITY_PCT = 98, 45
SEVERE_WMO = {65, 67, 75, 82, 86, 96, 99}    # heavy rain/snow, violent showers, hail storms
THUNDER_WMO = {95}                           # thunderstorm
WEATHER_LABELS = {1: "clear / partly cloudy", 2: "mist / overcast",
                  3: "light rain / snow", 4: "heavy rain / snow / storm"}
