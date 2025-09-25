# atfm/ctot.py
from __future__ import annotations
import pandas as pd
from datetime import timedelta

def derive_ctot_with_feasibility(row: pd.Series, buffer_min: int = 5):
    rt = row.get("regulated_time_utc")
    if pd.isna(rt):
        return pd.NaT, False

    if row["flight_type"] == "arrival":
        eet = pd.to_timedelta(row.get("origin_eet_to_vvts_minutes", 0), unit="m")
        ctot = rt - eet
        eobt = row.get("eobt_dt_utc")
        taxi_out = pd.to_timedelta(row.get("origin_taxi_out_minutes", 0), unit="m")
        push_ready = (eobt if pd.notna(eobt) else ctot) + taxi_out + timedelta(minutes=buffer_min)
        feasible = ctot >= push_ready
        if not feasible:
            ctot = push_ready
        return ctot, feasible

    return rt, True

def apply_ctot(df: pd.DataFrame) -> pd.DataFrame:
    res = df.apply(lambda r: derive_ctot_with_feasibility(r), axis=1, result_type="expand")
    df[["ctot_utc", "ctot_feasible"]] = res
    return df
