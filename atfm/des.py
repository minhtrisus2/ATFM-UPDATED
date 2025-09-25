# atfm/des.py
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional, Literal
import heapq
import pandas as pd
from .config import WAKE_SEPARATION_MIN, ROT_MIN, SEQUENCING_POLICY  # ← relative

OpType = Literal["ARR", "DEP"]

@dataclass(order=True)
class Candidate:
    t_req: datetime
    idx: int
    op: OpType
    wake: str

def _min_sep(prev_op: Optional[OpType], prev_wake: Optional[str], cur_op: OpType, cur_wake: str) -> int:
    if prev_op is None or prev_wake is None:
        return 0
    base = WAKE_SEPARATION_MIN.get((prev_wake, cur_wake), 2)
    return base + ROT_MIN.get(prev_op, 0)

def sequence_flights(pred_df: pd.DataFrame) -> pd.DataFrame:
    df = pred_df.sort_values("predicted_event_time_utc").reset_index(drop=True).copy()
    df["regulated_time_utc"] = pd.NaT

    arr_heap: List[Candidate] = []
    dep_heap: List[Candidate] = []
    for i, r in df.iterrows():
        op = "ARR" if r["flight_type"] == "arrival" else "DEP"
        cand = Candidate(t_req=r["predicted_event_time_utc"], idx=i, op=op, wake=r.get("wake", "M"))
        (heapq.heappush(arr_heap, cand) if op == "ARR" else heapq.heappush(dep_heap, cand))

    policy = []
    for op, k in SEQUENCING_POLICY["pattern"]:
        policy.extend([op] * k)
    p_len, p_ptr = len(policy), 0

    rwy_free: Optional[datetime] = None
    prev_op: Optional[OpType] = None
    prev_wake: Optional[str] = None

    while arr_heap or dep_heap:
        desired = policy[p_ptr % p_len]
        p_ptr += 1

        heap = arr_heap if desired == "ARR" else dep_heap
        if not heap:
            heap = dep_heap if desired == "ARR" else arr_heap
            if not heap:
                break

        cand = heapq.heappop(heap)
        t0 = cand.t_req
        sep_min = _min_sep(prev_op, prev_wake, cand.op, cand.wake)
        t_assign = t0 if rwy_free is None else max(t0, rwy_free)

        df.at[cand.idx, "regulated_time_utc"] = t_assign
        rwy_free = t_assign + timedelta(minutes=sep_min)
        prev_op, prev_wake = cand.op, cand.wake

    return df
