"""
Bike Sharing Daily Forecast Pipeline (Phase 2)

Open-Meteo (tomorrow's 24-hour weather forecast; archive API for dates > 5 days ago)
  -> raw rows in Kaggle format (notebook Step 12: calibrated temp/atemp/humidity/windspeed,
     rule-based weather 1–4 with a readable reason, US federal + DC holidays)
  -> make_features (shared with the training notebook)
  -> XGBoost (bike_demand_model.joblib)
  -> CSV output
  -> Microsoft Teams notification (with a ±15% range and guardrail warnings)

Usage:
    python daily_forecast.py                      # forecast tomorrow and post to Teams
    python daily_forecast.py --dry-run            # forecast only; print the Teams payload, do not post
    python daily_forecast.py --date 2026-12-01    # forecast a specific date (backfill / testing)
    python daily_forecast.py --weather-csv x.csv  # offline test: read weather from a local file instead of the API

Environment variables:
    TEAMS_WEBHOOK_URL   Teams Workflows webhook URL (never hard-code it in the script)

Settings:
    config.py           paths, location, report options and the model-bound constants from notebook Step 12
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
try:
    from zoneinfo import ZoneInfo          # Python 3.9+
except ImportError:                        # Python 3.8 (e.g. Anaconda base): fall back to pytz
    from pytz import timezone as ZoneInfo
    
import joblib
import numpy as np
import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar

from features import make_features

from config import (CALIBRATION, CONFIG, DRIZZLE_PRECIP_MM, HEAVY_PRECIP_MM, OVERCAST_CLOUD_PCT,
                    OVERCAST_HUMIDITY_PCT, RAIN_PRECIP_MM, SEVERE_WMO, TEMPERATURE_UNIT, THUNDER_WMO,
                    TRAIN_RANGES, WEATHER_LABELS, WIND_SPEED_UNIT)

# Settings live in config.py; secrets (TEAMS_WEBHOOK_URL) live in demo/.env.


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from a .env file into os.environ (no extra package needed).
    A variable already set in the shell wins over the file."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))


load_dotenv(CONFIG["env_path"])   # keep .env out of shared folders

# Open-Meteo API (program logic, not a tunable setting)
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ARCHIVE_LAG_DAYS = 5     # dates more than 5 days ago come from the historical archive
HOURLY_VARS = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "wind_speed_10m",
               "precipitation", "cloud_cover", "weather_code"]

log = logging.getLogger("bike_forecast")


# ──────────────────────────────────────────────────────────────
# 1. Extract: fetch the weather forecast
# ──────────────────────────────────────────────────────────────
def fetch_weather(target: date, retries: int = 3) -> pd.DataFrame:
    """Get 24 hourly rows for `target` from Open-Meteo, in local D.C. time.
    Dates more than 5 days ago come from the historical archive, later dates from the forecast."""
    today = datetime.now(ZoneInfo(CONFIG["timezone"])).date()
    url = ARCHIVE_URL if target <= today - timedelta(days=ARCHIVE_LAG_DAYS) else FORECAST_URL
    params = {
        "latitude": CONFIG["latitude"], "longitude": CONFIG["longitude"],
        "hourly": ",".join(HOURLY_VARS), "timezone": CONFIG["timezone"],
        "wind_speed_unit": WIND_SPEED_UNIT, "temperature_unit": TEMPERATURE_UNIT,
        "start_date": target.isoformat(), "end_date": target.isoformat(),
    }
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            df = pd.DataFrame(r.json()["hourly"]).rename(columns={"time": "datetime"})
            df["datetime"] = pd.to_datetime(df["datetime"])
            log.info("Weather source: %s", "archive" if url == ARCHIVE_URL else "forecast")
            return df
        except (requests.RequestException, ValueError, KeyError) as e:   # ValueError: non-JSON body
            # Transient network errors are common; retry with exponential backoff
            last_err = e
            log.warning("Open-Meteo attempt %d failed: %s", attempt, e)
            if attempt < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Open-Meteo request failed after {retries} tries ({url}): {last_err}. "
                       "The service may be temporarily down; try again in a few minutes.")


def validate_weather(df: pd.DataFrame, target: date) -> None:
    """Data-quality gate: stop the run rather than send out a forecast built on bad inputs."""
    missing_cols = [c for c in HOURLY_VARS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Weather data is missing columns: {missing_cols}")
    if len(df) != 24:
        raise ValueError(f"Expected 24 hourly rows, got {len(df)}")
    if set(df["datetime"].dt.date) != {target}:
        raise ValueError("Weather rows do not match the target date")
    if df[HOURLY_VARS].isna().any().any():
        raise ValueError(f"Missing values:\n{df[HOURLY_VARS].isna().sum()}")
    # Range checks catch unit mix-ups (e.g. °F instead of °C) or API anomalies
    if not df["temperature_2m"].between(-30, 50).all():
        raise ValueError("Temperature outside a plausible °C range")
    if not df["relative_humidity_2m"].between(0, 100).all():
        raise ValueError("Humidity outside the 0–100 range")
    if not df["cloud_cover"].between(0, 100).all():
        raise ValueError("Cloud cover outside the 0–100 range")
    if (df["precipitation"] < 0).any():
        raise ValueError("Negative precipitation")


# ──────────────────────────────────────────────────────────────
# 2. Transform: Open-Meteo -> the raw column format used in the notebook (Step 12a)
# ──────────────────────────────────────────────────────────────
def dc_holidays(start, end) -> set:
    """US federal holidays (observed) + DC Emancipation Day (16 Apr, moved to Fri/Mon at weekends)."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    days = set(USFederalHolidayCalendar().holidays(start, end).date)
    for year in range(start.year, end.year + 1):
        d = pd.Timestamp(year, 4, 16)
        d += pd.Timedelta(days={5: -1, 6: 1}.get(d.dayofweek, 0))
        if start <= d <= end:
            days.add(d.date())
    return days


def classify_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Open-Meteo rows -> Kaggle weather category 1–4 plus the rule that decided it (first match wins).

    Rules instead of a WMO-code lookup: Open-Meteo's "overcast" code splits ~50/50 between Kaggle
    1 and 2, and "light drizzle" spreads over 1, 2 and 3; precipitation amount, cloud cover and
    humidity separate them better.
    """
    precip, cloud = weather["precipitation"], weather["cloud_cover"]
    hum, code = weather["relative_humidity_2m"], weather["weather_code"].astype(int)
    rules = [
        (4, "heavy precipitation (>= 7.6 mm/h)", precip >= HEAVY_PRECIP_MM),
        (4, "severe weather code",               code.isin(SEVERE_WMO)),
        (3, "rain/snow (>= 0.4 mm/h)",           precip >= RAIN_PRECIP_MM),
        (3, "thunderstorm",                      code.isin(THUNDER_WMO)),
        (2, "drizzle trace (0.1-0.4 mm/h)",      precip >= DRIZZLE_PRECIP_MM),
        (2, "overcast and humid",                (cloud >= OVERCAST_CLOUD_PCT) & (hum > OVERCAST_HUMIDITY_PCT)),
    ]
    category = pd.Series(1, index=weather.index)
    reason = pd.Series("clear / broken clouds", index=weather.index)
    decided = pd.Series(False, index=weather.index)
    for cat, why, hit in rules:
        new = hit & ~decided
        category[new], reason[new], decided = cat, why, decided | new
    return pd.DataFrame({"weather": category.astype(int), "weather_reason": reason})


def weather_to_raw(weather: pd.DataFrame) -> pd.DataFrame:
    """Build rows with the same columns as Kaggle train.csv (then handed to make_features()),
    plus readable columns for the report that are not model inputs."""
    weather = weather.reset_index(drop=True)
    dt = weather["datetime"]
    out = pd.DataFrame({"datetime": dt})
    out["season"] = (dt.dt.month - 1) // 3 + 1                        # calendar quarter, as in train.csv
    out["holiday"] = dt.dt.date.isin(dc_holidays(dt.min(), dt.max())).astype(int)
    out["workingday"] = ((dt.dt.dayofweek < 5) & (out["holiday"] == 0)).astype(int)
    out = out.join(classify_weather(weather))
    for col, (api_col, slope, intercept) in CALIBRATION.items():
        out[col] = slope * weather[api_col] + intercept
    out["humidity"] = out["humidity"].clip(0, 100)
    out["windspeed"] = out["windspeed"].clip(lower=0)
    # readable values for the report (not model inputs)
    out["temp_c"], out["feels_like_c"] = weather["temperature_2m"], weather["apparent_temperature"]
    out["precip_mm"], out["cloud_pct"] = weather["precipitation"], weather["cloud_cover"]
    out["wmo_code"] = weather["weather_code"].astype(int)
    out["weather_label"] = out["weather"].map(WEATHER_LABELS)
    flags = pd.Series("", index=out.index)
    for col, (lo, hi) in TRAIN_RANGES.items():
        flags[(out[col] < lo) | (out[col] > hi)] += f"{col} outside training range; "
    out["outside_training_range"] = flags.str.rstrip("; ")
    return out


# ──────────────────────────────────────────────────────────────
# 3. Predict
# ──────────────────────────────────────────────────────────────
def load_model_pack(path: Path) -> dict:
    """Load the model artifact saved by the notebook: {"model", "features", "trained_through", ...}."""
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    try:
        import xgboost
        if xgboost.__version__ != CONFIG["expected_xgboost"]:
            log.warning("xgboost %s installed, model trained with %s — install the pinned version",
                        xgboost.__version__, CONFIG["expected_xgboost"])
    except ImportError:
        raise ImportError("xgboost is required to load the model: pip install -r requirements.txt")

    pack = joblib.load(path)  # only ever load files we produced ourselves (joblib can execute code)
    for key in ("model", "features"):
        if key not in pack:
            raise KeyError(f"Model artifact is missing '{key}'")
    return pack


# Guardrail reasons (notebook Steps 8 and 12b), also used to group them in the Teams card
REVIEW_RAIN = "rain/snow (rainy rush hours are under-predicted)"
REVIEW_HEAVY = "heavy weather (only 1 training hour)"
REVIEW_HOLIDAY = "holiday (few in training data)"
REVIEW_RANGE = "weather outside training range"


def run_prediction(raw: pd.DataFrame, pack: dict) -> pd.DataFrame:
    """Predict hourly rentals and flag hours a planner should check (notebook Step 12b predict_raw)."""
    X = make_features(raw)[pack["features"]]                     # column order must match training
    pred = np.clip(np.expm1(pack["model"].predict(X)), 0, None)  # model was trained on log1p(count)
    out = raw.copy()
    out.insert(1, "hour", out["datetime"].dt.hour)
    out["predicted"] = pred
    review = pd.Series("", index=out.index)
    review[out["weather"] >= 3] += REVIEW_RAIN + "; "
    review[out["weather"] == 4] += REVIEW_HEAVY + "; "
    review[out["holiday"] == 1] += REVIEW_HOLIDAY + "; "
    review[out["outside_training_range"] != ""] += REVIEW_RANGE + "; "
    out["needs_review"] = review.str.rstrip("; ")
    return out


def summarize(pred: pd.DataFrame, target: date, pack: dict) -> dict:
    total = float(pred["predicted"].sum())
    peaks = pred.nlargest(CONFIG["top_k_peaks"], "predicted").sort_values("hour")
    flagged = pred[pred["needs_review"] != ""]
    reasons = sorted({r for cell in flagged["needs_review"] for r in cell.split("; ")})
    return {
        "date": target.isoformat(),
        "weekday": target.strftime("%A"),
        "holiday": bool(pred["holiday"].iloc[0]),
        "total": int(round(total)),
        "low": int(round(total * (1 - CONFIG["range_pct"]))),
        "high": int(round(total * (1 + CONFIG["range_pct"]))),
        "peak_hours": [{"hour": int(r.hour), "demand": int(round(r.predicted))}
                       for r in peaks.itertuples()],
        "hourly": [int(round(v)) for v in pred["predicted"]],
        "weather": {
            "temp_min_c": float(pred["temp_c"].min()),
            "temp_max_c": float(pred["temp_c"].max()),
            "precip_mm": float(pred["precip_mm"].sum()),
            "hours_by_category": {int(k): int(v)
                                  for k, v in pred["weather"].value_counts().sort_index().items()},
        },
        "flagged_hours": [int(h) for h in flagged["hour"]],
        "flag_reasons": reasons,
        "needs_review": len(flagged) > 0,
        "trained_through": pack.get("trained_through", "n/a"),
        "test_mae": pack.get("test_metrics", {}).get("MAE"),
    }


# ──────────────────────────────────────────────────────────────
# 4. Load / Notify
# ──────────────────────────────────────────────────────────────
def save_outputs(pred: pd.DataFrame, summary: dict) -> Path:
    out_dir = CONFIG["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"forecast_{summary['date']}.csv"
    cols = ["datetime", "hour", "predicted", "needs_review",
            "temp_c", "feels_like_c", "precip_mm", "cloud_pct", "wmo_code",
            "weather", "weather_label", "weather_reason", "holiday", "workingday", "season",
            "temp", "atemp", "humidity", "windspeed", "outside_training_range"]
    pred[cols].round(3).assign(run_at=datetime.now().isoformat(timespec="seconds")).to_csv(path, index=False)
    return path


def build_teams_payload(s: dict) -> dict:
    """Build an Adaptive Card for a Teams Workflows webhook.

    The legacy Office 365 Connector webhooks were retired in May 2026,
    so the payload uses the Adaptive Card format that Workflows accepts.
    """
    peak_text = ", ".join(f"{p['hour']:02d}:00 (~{p['demand']})" for p in s["peak_hours"])
    hourly_rows = [{"title": f"{h:02d}–{h + 5:02d}",
                    "value": " · ".join(str(v) for v in s["hourly"][h:h + 6])}
                   for h in range(0, 24, 6)]
    w = s["weather"]
    cat_text = ", ".join(f"{n}h {WEATHER_LABELS[k]}" for k, n in w["hours_by_category"].items())
    weather_text = (f"{w['temp_min_c']:.0f}–{w['temp_max_c']:.0f} °C, "
                    f"{w['precip_mm']:.1f} mm precipitation · {cat_text}")
    title = f"🚲 Tomorrow's demand forecast | {s['date']} ({s['weekday']}{', holiday' if s['holiday'] else ''})"
    body = [
        {"type": "TextBlock", "size": "Large", "weight": "Bolder", "text": title, "wrap": True},
        {"type": "FactSet", "facts": [
            {"title": "Expected rentals", "value": f"{s['total']:,}"},
            {"title": "Likely range", "value": f"{s['low']:,} – {s['high']:,} (±15%)"},
            {"title": "Peak hours", "value": peak_text},
            {"title": "Weather", "value": weather_text},
        ]},
    ]
    if s["needs_review"]:
        hrs = ("all day" if len(s["flagged_hours"]) == 24
               else "hours " + ", ".join(f"{h:02d}" for h in s["flagged_hours"]))
        body.append({"type": "TextBlock", "color": "Attention", "weight": "Bolder", "wrap": True,
                     "text": f"⚠️ Planner review needed ({hrs}): {' / '.join(s['flag_reasons'])}. "
                             f"Model error is roughly 2× normal in these conditions."})
    mae = f" · test MAE {s['test_mae']:.0f} bikes/hour" if s["test_mae"] is not None else ""
    body += [
        {"type": "TextBlock", "text": "Hourly forecast", "weight": "Bolder", "spacing": "Medium"},
        {"type": "FactSet", "facts": hourly_rows},
        {"type": "TextBlock", "isSubtle": True, "size": "Small", "wrap": True,
         "text": f"XGBoost · trained through {s['trained_through']}{mae} · "
                 f"uses forecast weather, so real-world error is likely higher"},
    ]
    card = {"$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
            "type": "AdaptiveCard", "version": "1.4", "body": body}
    return {"type": "message",
            "attachments": [{"contentType": "application/vnd.microsoft.card.adaptive", "content": card}]}


def post_to_teams(payload: dict, retries: int = 3) -> None:
    url = os.environ.get("TEAMS_WEBHOOK_URL")
    if not url:
        raise EnvironmentError("TEAMS_WEBHOOK_URL is not set")
    for attempt in range(1, retries + 1):
        r = requests.post(url, json=payload, timeout=20)
        if r.status_code in (200, 202):
            return
        log.warning("Teams attempt %d: HTTP %s %s", attempt, r.status_code, r.text[:200])
        time.sleep(2 ** attempt)
    raise RuntimeError("Teams webhook failed")


def notify_failure(err: Exception, target: date) -> None:
    """Notify on failure too; otherwise 'no message' could mean either 'did not run' or 'crashed'."""
    payload = {"type": "message", "attachments": [{
        "contentType": "application/vnd.microsoft.card.adaptive",
        "content": {"type": "AdaptiveCard", "version": "1.4", "body": [
            {"type": "TextBlock", "text": f"⚠️ Bike forecast FAILED | {target}",
             "weight": "Bolder", "color": "Attention"},
            {"type": "TextBlock", "text": f"{type(err).__name__}: {err}", "wrap": True},
        ]}}]}
    try:
        post_to_teams(payload, retries=1)
    except Exception as e:
        log.error("Failure notification also failed: %s", e)


# ──────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────
def setup_logging() -> None:
    CONFIG["log_dir"].mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(CONFIG["log_dir"] / "pipeline.log", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="Forecast date YYYY-MM-DD (default: tomorrow in D.C. local time)")
    ap.add_argument("--dry-run", action="store_true", help="Do not post to Teams; print the payload instead")
    ap.add_argument("--weather-csv", help="Offline test: weather CSV with datetime + Open-Meteo hourly columns (incl. precipitation, cloud_cover)")
    args = ap.parse_args()

    setup_logging()
    target = (date.fromisoformat(args.date) if args.date
              else datetime.now(ZoneInfo(CONFIG["timezone"])).date() + timedelta(days=1))
    log.info("Run start | target=%s", target)

    try:
        pack = load_model_pack(CONFIG["model_path"])
        weather = (pd.read_csv(args.weather_csv, parse_dates=["datetime"]) if args.weather_csv
                   else fetch_weather(target))
        validate_weather(weather, target)

        pred = run_prediction(weather_to_raw(weather), pack)
        summary = summarize(pred, target, pack)
        csv_path = save_outputs(pred, summary)
        log.info("Saved %s | total=%s range=%s–%s review=%s",
                 csv_path, summary["total"], summary["low"], summary["high"], summary["needs_review"])

        payload = build_teams_payload(summary)
        if args.dry_run:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            post_to_teams(payload)
            log.info("Teams notified")
        return 0
    except Exception as e:
        log.exception("Pipeline failed")
        if not args.dry_run and os.environ.get("TEAMS_WEBHOOK_URL"):
            notify_failure(e, target)
        return 1


if __name__ == "__main__":
    sys.exit(main())
