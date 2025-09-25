# atfm/preprocessing.py
from __future__ import annotations
import pandas as pd
import numpy as np
from datetime import timedelta
from .config import VVTS_TZ_OFFSET_HOURS  # ← relative import

# map tối thiểu ICAO type -> wake
ICAO_TYPE_TO_WAKE = {
    "A359": "H", "A35K": "H", "B77W": "H", "B788": "H", "B789": "H", "B744": "H",
    "A320": "M", "A20N": "M", "A321": "M", "A21N": "M", "B737": "M", "B738": "M", "B39M": "M", "E190": "M",
    "AT72": "L", "C208": "L",
}

def _ensure_wake(df: pd.DataFrame) -> pd.DataFrame:
    if "wake" not in df.columns:
        if "aircraft_type" in df.columns:
            df["wake"] = df["aircraft_type"].map(ICAO_TYPE_TO_WAKE).fillna("M")
        else:
            df["wake"] = "M"
    return df

def load_data(schedule_csv: str, eets_csv: str) -> pd.DataFrame:
    sched = pd.read_csv(schedule_csv)
    eets  = pd.read_csv(eets_csv)

    # chuẩn thời gian: giả sử input local -> về UTC
    time_cols = [c for c in ["eobt", "event_time", "etot", "eldt", "eibt"] if c in sched.columns]
    for col in time_cols:
        sched[col] = pd.to_datetime(sched[col], errors="coerce")
        sched[col] = sched[col] - pd.to_timedelta(VVTS_TZ_OFFSET_HOURS, unit="h")

    # merge EET/Taxi theo origin/destination
    df = sched.merge(eets, how="left", on=["origin", "destination"])

    if "flight_type" not in df.columns:
        raise ValueError("schedule missing flight_type")
    if "event_time" not in df.columns:
        raise ValueError("schedule missing event_time (initial event time)")

    df.rename(columns={"event_time": "event_time_utc"}, inplace=True)
    if "eobt" in df.columns:
        df.rename(columns={"eobt": "eobt_dt_utc"}, inplace=True)

    df = _ensure_wake(df)
    return df

def generate_pre_tactical_demand_data(initial_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    df = initial_df.copy()
    n = len(df)
    rng = np.random.default_rng(seed)

    df["prediction_delay_minutes"] = 0.0

    # 15% chuyến có delay ngẫu nhiên 5–45’
    m_delay = rng.random(n) < 0.15
    delay_vals = rng.integers(5, 46, size=n)
    df.loc[m_delay, "prediction_delay_minutes"] += delay_vals[m_delay]

    # 10% ARR có biến động EET ±20’
    m_arr = df["flight_type"].eq("arrival")
    m_eet = m_arr & (rng.random(n) < 0.10)
    eet_delta = rng.integers(-20, 21, size=n)
    df.loc[m_eet, "prediction_delay_minutes"] += eet_delta[m_eet]

    df["is_predicted_delayed"] = df["prediction_delay_minutes"].ne(0)
    df["predicted_event_time_utc"] = df["event_time_utc"] + pd.to_timedelta(
        df["prediction_delay_minutes"], unit="m"
    )
    df["predicted_event_time_local"] = df["predicted_event_time_utc"] + timedelta(hours=VVTS_TZ_OFFSET_HOURS)
    return df
