"""
Shared feature definitions.

Both training (notebook Step 3) and daily inference (daily_forecast.py) import this
module, so the two always apply exactly the same transformation. Keeping a single
source of truth prevents training-serving skew.

The logic is identical to make_features() in Bike_Demand_Model.ipynb.
"""
import pandas as pd

FEATURES = ["hour", "dayofweek", "month", "year", "season", "holiday", "workingday",
            "weather", "temp", "atemp", "humidity", "windspeed"]


def make_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw rows into model inputs.

    `raw` must contain: datetime, season, holiday, workingday, weather,
    temp, atemp, humidity, windspeed (same columns as Kaggle train.csv).
    """
    X = pd.DataFrame(index=raw.index)
    dt = pd.to_datetime(raw["datetime"])
    X["hour"] = dt.dt.hour
    X["dayofweek"] = dt.dt.dayofweek            # 0 = Monday
    X["month"] = dt.dt.month
    X["year"] = (dt.dt.year - 2011).clip(0, 1)  # 0 = 2011, 1 = 2012+ (2026 is treated as the 2012 level)
    for c in ["season", "holiday", "workingday", "weather", "temp", "atemp", "humidity", "windspeed"]:
        X[c] = raw[c]
    return X[FEATURES]
