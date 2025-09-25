# atfm/pipeline.py
import pandas as pd
from .preprocessing import load_data, generate_pre_tactical_demand_data  # ← relative
from .des import sequence_flights
from .ctot import apply_ctot

def simulate_day(schedule_csv: str, eets_csv: str) -> pd.DataFrame:
    base = load_data(schedule_csv, eets_csv)
    pred = generate_pre_tactical_demand_data(base, seed=42)
    des  = sequence_flights(pred)
    out  = pred.drop(columns=["regulated_time_utc"], errors="ignore").join(
        des[["regulated_time_utc"]]
    )
    out  = apply_ctot(out)
    out["atfm_delay_minutes"] = (
        (out["regulated_time_utc"] - out["predicted_event_time_utc"]).dt.total_seconds() / 60.0
    )
    return out
