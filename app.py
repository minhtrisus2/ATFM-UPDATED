# app.py
import os
import random
import heapq
from datetime import datetime, timedelta, time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ─────────────────────────────
# Cấu hình trang & Hằng số
# ─────────────────────────────
st.set_page_config(page_title="ATFM Simulation Dashboard - VVTS (Hoàn Chỉnh)", layout="wide")

VVTS_CONFIG = {
    "takeoff_capacity_hourly": 24,          # Năng lực cất cánh mặc định mỗi giờ
    "landing_capacity_hourly": 24,          # Năng lực hạ cánh mặc định mỗi giờ
    "taxi_out_time_minutes": 15,            # STT taxi-out mặc định cho DEP từ VVTS (fallback)
    "min_separation_minutes": 2,            # Khoảng cách tối thiểu giữa 2 lượt cất/hạ
    "airport_timezone_offset_hours": 7      # UTC+7
}

# ─────────────────────────────
# Schema hiển thị (FIX double return)
# ─────────────────────────────
def get_empty_display_dataframe_schema():
    columns_with_types = {
        'callsign': 'string', 'origin': 'string', 'destination': 'string', 'aircraft_type': 'string',
        'eobt_dt_local': 'datetime64[ns]', 'eobt_dt_utc': 'datetime64[ns]',
        'eldt_dt_utc': 'datetime64[ns]', 'eet_minutes': 'float64', 'eet_delta': 'timedelta64[ns]',
        'cldt_dt_utc': 'datetime64[ns]', 'etot_dt_utc': 'datetime64[ns]',
        'atfm_delay_minutes': 'float64', 'is_regulated': 'boolean', 'flight_type': 'string', 'flight_scope': 'string',
        'regulated_time_utc': 'datetime64[ns]', 'original_event_time_utc': 'datetime64[ns]',
        'regulated_time_local': 'datetime64[ns]', 'original_event_time_local': 'datetime64[ns]',
        'eobt_dt_local_display': 'string', 'ctot_new_local': 'string',
        'new_scheduled_time_local': 'string', 'original_scheduled_time_local': 'string',

        # eets merge output
        'eet_to_vvts_minutes': 'float64', 'eet_from_vvts_minutes': 'float64',
        'taxi_in_minutes': 'float64', 'taxi_out_minutes': 'float64',
        'origin_eet_to_vvts_minutes': 'float64', 'origin_eet_from_vvts_minutes': 'float64',
        'origin_taxi_in_minutes': 'float64', 'origin_taxi_out_minutes': 'float64',
        'dest_eet_to_vvts_minutes': 'float64', 'dest_eet_from_vvts_minutes': 'float64',
        'dest_taxi_in_minutes': 'float64', 'dest_taxi_out_minutes': 'float64',

        # initial schedule additions
        'etot_origin_dt_utc': 'datetime64[ns]', 'eet_to_vvts_delta': 'timedelta64[ns]', 'eibt_vvts_dt_utc': 'datetime64[ns]',
        'eet_from_vvts_delta': 'timedelta64[ns]', 'eldt_at_dest_dt_utc': 'datetime64[ns]', 'eibt_at_dest_dt_utc': 'datetime64[ns]',

        # strategic strings
        'EOBT_local_str': 'string', 'ETOT_local_str': 'string', 'ELDT_local_str': 'string', 'EIBT_local_str': 'string',
        'EOBT_origin_local_str': 'string', 'ETOT_origin_local_str': 'string', 'ELDT_vvts_dt_local_str': 'string', 'EIBT_vvts_dt_local_str': 'string',

        # Pre-tactical
        'predicted_event_time_utc': 'datetime64[ns]',
        'predicted_event_time_local': 'datetime64[ns]',
        'is_predicted_delayed': 'boolean',
        'prediction_delay_minutes': 'float64',

        # compliance / monitoring
        'actual_time_utc': 'datetime64[ns]',
        'slot_compliance': 'boolean',
        'compliance_offset_minutes': 'float64'
    }
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in columns_with_types.items()})

# ─────────────────────────────
# Load & hợp nhất dữ liệu
# ─────────────────────────────
@st.cache_data
def load_data():
    """
    Yêu cầu:
      - vvts_schedule.csv: có cột flight_date (YYYY-MM-DD), eobt (HH:MM), origin, destination, callsign, aircraft_type
      - eets.csv: cột airport_code, eet_to_vvts_minutes, eet_from_vvts_minutes, taxi_in_minutes, taxi_out_minutes
    """
    try:
        script_dir = os.path.dirname(os.path.realpath(__file__))
        schedule_path = os.path.join(script_dir, 'vvts_schedule.csv')
        eets_path = os.path.join(script_dir, 'eets.csv')

        flights_df = pd.read_csv(schedule_path)
        eets_df = pd.read_csv(eets_path)

        # EOBT local -> UTC
        flights_df['eobt_dt_local'] = pd.to_datetime(
            flights_df['flight_date'] + ' ' + flights_df['eobt'],
            format='%Y-%m-%d %H:%M',
            errors='coerce'
        )
        flights_df.dropna(subset=['eobt_dt_local'], inplace=True)
        flights_df['eobt_dt_utc'] = flights_df['eobt_dt_local'] - timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours'])

        if 'aircraft_type' not in flights_df.columns:
            flights_df['aircraft_type'] = 'N/A'
            st.warning("File 'vvts_schedule.csv' thiếu cột 'aircraft_type'. Đã thêm cột rỗng.")

        # Merge eets cho ORIGIN
        eets_origin_map = {
            'airport_code': 'origin_airport_code',
            'eet_to_vvts_minutes': 'origin_eet_to_vvts_minutes',
            'eet_from_vvts_minutes': 'origin_eet_from_vvts_minutes',
            'taxi_in_minutes': 'origin_taxi_in_minutes',
            'taxi_out_minutes': 'origin_taxi_out_minutes'
        }
        flights_df = flights_df.merge(eets_df.rename(columns=eets_origin_map),
                                      left_on='origin', right_on='origin_airport_code', how='left')
        flights_df.drop(columns=['origin_airport_code'], inplace=True, errors='ignore')

        # Merge eets cho DEST
        eets_dest_map = {
            'airport_code': 'dest_airport_code',
            'eet_to_vvts_minutes': 'dest_eet_to_vvts_minutes',
            'eet_from_vvts_minutes': 'dest_eet_from_vvts_minutes',
            'taxi_in_minutes': 'dest_taxi_in_minutes',
            'taxi_out_minutes': 'dest_taxi_out_minutes'
        }
        flights_df = flights_df.merge(eets_df.rename(columns=eets_dest_map),
                                      left_on='destination', right_on='dest_airport_code', how='left')
        flights_df.drop(columns=['dest_airport_code'], inplace=True, errors='ignore')

        # Fill NaN hợp lý
        for col in ['origin_eet_to_vvts_minutes', 'origin_eet_from_vvts_minutes', 'origin_taxi_in_minutes', 'origin_taxi_out_minutes',
                    'dest_eet_to_vvts_minutes', 'dest_eet_from_vvts_minutes', 'dest_taxi_in_minutes', 'dest_taxi_out_minutes']:
            base = 15 if 'taxi' in col else 60
            flights_df[col] = pd.to_numeric(flights_df[col], errors='coerce').fillna(base)

        # Phân loại nội địa/quốc tế
        flights_df['flight_scope'] = flights_df.apply(
            lambda r: 'domestic' if str(r['origin']).startswith('VV') and str(r['destination']).startswith('VV') else 'international',
            axis=1
        )

        return flights_df, eets_df
    except FileNotFoundError:
        st.error("Không tìm thấy dữ liệu. Đảm bảo 'vvts_schedule.csv' & 'eets.csv' nằm cùng thư mục.")
        return None, None
    except Exception as e:
        st.error(f"Lỗi khi tải/merge dữ liệu: {e}")
        return None, None

# ─────────────────────────────
# Initial schedules
# ─────────────────────────────
def calculate_initial_schedules(flights_df: pd.DataFrame, eets_df: pd.DataFrame):
    # ARR: flights có destination == VVTS
    arrivals_df = flights_df[flights_df['destination'] == 'VVTS'].copy()
    arrivals_df['origin_taxi_out_delta'] = pd.to_timedelta(arrivals_df['origin_taxi_out_minutes'], unit='m', errors='coerce')
    arrivals_df['etot_origin_dt_utc'] = arrivals_df['eobt_dt_utc'] + arrivals_df['origin_taxi_out_delta']
    arrivals_df['eet_to_vvts_delta'] = pd.to_timedelta(arrivals_df['origin_eet_to_vvts_minutes'], unit='m', errors='coerce')
    arrivals_df['eldt_dt_utc'] = arrivals_df['etot_origin_dt_utc'] + arrivals_df['eet_to_vvts_delta']
    arrivals_df['eibt_vvts_dt_utc'] = arrivals_df['eldt_dt_utc'] + pd.to_timedelta(arrivals_df['dest_taxi_in_minutes'], unit='m', errors='coerce')

    # DEP: flights có origin == VVTS
    departures_df = flights_df[flights_df['origin'] == 'VVTS'].copy()
    # ETOT tại VVTS = EOBT + taxi-out VVTS (fallback config nếu thiếu dest_taxi_out)
    taxi_out_vvts = departures_df['dest_taxi_out_minutes'].fillna(VVTS_CONFIG['taxi_out_time_minutes'])
    departures_df['etot_dt_utc'] = departures_df['eobt_dt_utc'] + pd.to_timedelta(taxi_out_vvts, unit='m', errors='coerce')
    departures_df['eet_from_vvts_delta'] = pd.to_timedelta(departures_df['dest_eet_from_vvts_minutes'], unit='m', errors='coerce')
    departures_df['eldt_at_dest_dt_utc'] = departures_df['etot_dt_utc'] + departures_df['eet_from_vvts_delta']
    departures_df['eibt_at_dest_dt_utc'] = departures_df['eldt_at_dest_dt_utc'] + pd.to_timedelta(departures_df['dest_taxi_in_minutes'], unit='m', errors='coerce')

    return arrivals_df, departures_df

# ─────────────────────────────
# Pre-tactical (VECTOR HÓA)
# ─────────────────────────────
def generate_pre_tactical_demand_data(all_initial_traffic_df: pd.DataFrame) -> pd.DataFrame:
    """
    Vector hóa hoàn toàn, bỏ iterrows().
    - 15% chuyến delay 5–45'
    - 10% ARR biến động EET ±20'
    """
    df = all_initial_traffic_df.copy()

    # đảm bảo trường cần thiết
    if 'event_time_utc' not in df.columns:
        raise ValueError("Thiếu cột 'event_time_utc' trong dữ liệu pre-tactical input.")

    n = len(df)
    rng = np.random.default_rng(42)

    df['prediction_delay_minutes'] = 0.0
    df['is_predicted_delayed'] = False

    # 15% delay ngẫu nhiên
    m_delay = rng.random(n) < 0.15
    delays = rng.integers(5, 46, size=n)
    df.loc[m_delay, 'prediction_delay_minutes'] += delays[m_delay]
    df.loc[m_delay, 'is_predicted_delayed'] = True

    # 10% ARR thay đổi EET ±20'
    m_arr = df['flight_type'].eq('arrival')
    m_eet = m_arr & (rng.random(n) < 0.10)
    eet_delta = rng.integers(-20, 21, size=n)
    df.loc[m_eet, 'prediction_delay_minutes'] += eet_delta[m_eet]
    df.loc[m_eet, 'is_predicted_delayed'] = True

    # predicted times
    df['predicted_event_time_utc'] = df['event_time_utc'] + pd.to_timedelta(df['prediction_delay_minutes'], unit='m')
    df['predicted_event_time_local'] = df['predicted_event_time_utc'] + timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours'])
    return df

# ─────────────────────────────
# GDP: phân bổ slot chia đều (giữ nguyên tinh thần, làm sạch)
# ─────────────────────────────
def run_gdp_simulation_for_all_traffic(initial_all_traffic_df: pd.DataFrame,
                                       takeoff_capacity_hourly: int,
                                       landing_capacity_hourly: int,
                                       reduced_capacity_events: list):
    """
    Thuật toán slot theo giờ:
      - Xây heap slot ARR/DEP cho toàn phạm vi thời gian
      - Mỗi chuyến gán slot >= predicted_event_time_utc
    """
    all_traffic = initial_all_traffic_df.copy()
    all_traffic['regulated_time_utc'] = pd.NaT
    all_traffic['atfm_delay_minutes'] = 0.0
    all_traffic['is_regulated'] = False

    all_traffic.sort_values(by='predicted_event_time_utc', inplace=True)

    if all_traffic.empty:
        return all_traffic

    start_hour = all_traffic['predicted_event_time_utc'].min().floor('H')
    end_hour = all_traffic['predicted_event_time_utc'].max().ceil('H') + timedelta(hours=6)

    arrival_slots, departure_slots = [], []
    current = start_hour

    def hour_cap_at(t_local_hour_utc):
        arr_cap = landing_capacity_hourly
        dep_cap = takeoff_capacity_hourly
        for ev in reduced_capacity_events:
            if ev['start_time_utc'] <= t_local_hour_utc < ev['end_time_utc']:
                total_cap = min(takeoff_capacity_hourly + landing_capacity_hourly, ev['new_capacity'])
                arr_cap = min(landing_capacity_hourly, total_cap // 2)
                dep_cap = max(0, total_cap - arr_cap)
                break
        return arr_cap, dep_cap

    while current <= end_hour:
        arr_cap, dep_cap = hour_cap_at(current)
        if arr_cap > 0:
            interval = 60 / arr_cap
            for i in range(int(arr_cap)):
                heapq.heappush(arrival_slots, current + timedelta(minutes=i * interval))
        if dep_cap > 0:
            interval = 60 / dep_cap
            for i in range(int(dep_cap)):
                heapq.heappush(departure_slots, current + timedelta(minutes=i * interval))
        current += timedelta(hours=1)

    for idx, row in all_traffic.iterrows():
        desired_time = row['predicted_event_time_utc']
        heap = arrival_slots if row['flight_type'] == 'arrival' else departure_slots
        slot_time = None
        while heap:
            t = heapq.heappop(heap)
            if t >= desired_time:
                slot_time = t
                break
        if slot_time is None:
            slot_time = desired_time

        all_traffic.at[idx, 'regulated_time_utc'] = slot_time
        delay = (slot_time - desired_time).total_seconds() / 60.0
        if delay > 0.1:
            all_traffic.at[idx, 'atfm_delay_minutes'] = delay
            all_traffic.at[idx, 'is_regulated'] = True

    # Hậu xử lý hiển thị
    tz = timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours'])
    df_out = all_traffic.copy()
    df_out['regulated_time_local'] = df_out['regulated_time_utc'] + tz
    df_out['original_event_time_local'] = df_out['original_event_time_utc'] + tz if 'original_event_time_utc' in df_out.columns else pd.NaT
    df_out['eobt_dt_local_display'] = df_out.get('eobt_dt_local', pd.Series(dtype='datetime64[ns]')).dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')

    def calculate_ctot_utc(r):
        if pd.isna(r['regulated_time_utc']): return pd.NaT
        if r['flight_type'] == 'arrival':
            eet = pd.to_timedelta(r.get('origin_eet_to_vvts_minutes', 0), unit='m', errors='coerce')
            if pd.isna(eet): eet = timedelta(0)
            return r['regulated_time_utc'] - eet
        return r['regulated_time_utc']

    df_out['ctot_utc'] = df_out.apply(calculate_ctot_utc, axis=1)
    df_out['ctot_new_local'] = (df_out['ctot_utc'] + tz).dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
    df_out.drop(columns=['ctot_utc'], inplace=True)

    df_out['new_scheduled_time_local'] = df_out['regulated_time_local'].dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
    df_out['original_scheduled_time_local'] = df_out['original_event_time_local'].dt.strftime('%Y-%m-%d %H:%M:%S').fillna('') if 'original_event_time_local' in df_out.columns else ''

    # đảm bảo theo schema
    final_cols = get_empty_display_dataframe_schema().columns
    for c in final_cols:
        if c not in df_out.columns:
            df_out[c] = pd.NA
    return df_out

# ─────────────────────────────
# GDP 2 bước (Dual-Pass) — giữ API, làm sạch
# ─────────────────────────────
def run_dual_pass_gdp_simulation(pre_tactical_df: pd.DataFrame,
                                 takeoff_capacity: int,
                                 landing_capacity: int,
                                 capacity_events: list,
                                 timezone_offset_hours: int):
    st.info("Bắt đầu GDP 2 bước...")

    arr_df = pre_tactical_df[pre_tactical_df['flight_type'] == 'arrival'].copy()
    dep_df = pre_tactical_df[pre_tactical_df['flight_type'] == 'departure'].copy()

    # A) Arrival pass
    st.info("Bước A: Điều tiết ARR...")
    regulated_arrivals = arr_df.copy()
    if not arr_df.empty:
        arr_df['predicted_event_time_local'] = arr_df['predicted_event_time_utc'] + timedelta(hours=timezone_offset_hours)
        hourly_arr = arr_df.groupby(arr_df['predicted_event_time_local'].dt.floor('H')).size()
        demand_df = pd.DataFrame({'predicted_demand': hourly_arr})
        demand_df['capacity'] = landing_capacity
        congested = demand_df[demand_df['predicted_demand'] > demand_df['capacity']].index

        if len(congested) > 0:
            st.warning(f"Có {len(congested)} giờ ARR tắc nghẽn.")
            start_utc = congested.min() - timedelta(hours=timezone_offset_hours)
            end_utc = congested.max() + timedelta(hours=1) - timedelta(hours=timezone_offset_hours)

            to_reg = arr_df[(arr_df['predicted_event_time_utc'] >= start_utc) &
                            (arr_df['predicted_event_time_utc'] < end_utc)].copy()
            not_reg = arr_df.drop(to_reg.index).copy()

            to_reg.sort_values('predicted_event_time_utc', inplace=True)
            slot_interval = 60 / max(1, landing_capacity)
            cur = start_utc
            for i, r in to_reg.iterrows():
                t = max(cur, r['predicted_event_time_utc'])
                to_reg.at[i, 'regulated_time_utc'] = t
                cur = t + timedelta(minutes=slot_interval)
            not_reg['regulated_time_utc'] = not_reg['predicted_event_time_utc']
            regulated_arrivals = pd.concat([to_reg, not_reg])
        else:
            st.success("Luồng ARR thông thoáng.")
            regulated_arrivals['regulated_time_utc'] = regulated_arrivals['predicted_event_time_utc']
    else:
        st.success("Không có ARR.")

    # B) Departure pass
    st.info("Bước B: Điều tiết DEP...")
    regulated_departures = dep_df.copy()
    total_cap = takeoff_capacity + landing_capacity

    if not dep_df.empty:
        regulated_arrivals['regulated_time_local'] = regulated_arrivals['regulated_time_utc'] + timedelta(hours=timezone_offset_hours)
        dep_df['predicted_event_time_local'] = dep_df['predicted_event_time_utc'] + timedelta(hours=timezone_offset_hours)

        arr_per_h = regulated_arrivals.groupby(regulated_arrivals['regulated_time_local'].dt.floor('H')).size() if not regulated_arrivals.empty else pd.Series(dtype=int)
        dep_pred_per_h = dep_df.groupby(dep_df['predicted_event_time_local'].dt.floor('H')).size()

        start_h = min(dep_pred_per_h.index.min(), arr_per_h.index.min()) if not arr_per_h.empty else dep_pred_per_h.index.min()
        end_h = max(dep_pred_per_h.index.max(), arr_per_h.index.max()) if not arr_per_h.empty else dep_pred_per_h.index.max()
        full_hours = pd.date_range(start=start_h.floor('H'), end=end_h.floor('H'), freq='H')

        hourly = pd.DataFrame(index=full_hours)
        hourly['regulated_arrivals'] = arr_per_h.reindex(full_hours, fill_value=0)
        hourly['predicted_departures'] = dep_pred_per_h.reindex(full_hours, fill_value=0)
        hourly['departure_capacity'] = (total_cap - hourly['regulated_arrivals']).clip(lower=max(1, takeoff_capacity // 4))

        congested_dep_hours = hourly[hourly['predicted_departures'] > hourly['departure_capacity']].index

        if len(congested_dep_hours) > 0:
            st.warning(f"Có {len(congested_dep_hours)} giờ DEP tắc nghẽn.")
            dep_start_utc = congested_dep_hours.min() - timedelta(hours=timezone_offset_hours)

            to_reg = dep_df[dep_df['predicted_event_time_utc'] >= dep_start_utc].copy()
            not_reg = dep_df.drop(to_reg.index).copy()

            to_reg.sort_values('predicted_event_time_utc', inplace=True)
            cur = dep_start_utc
            for i, r in to_reg.iterrows():
                t = max(cur, r['predicted_event_time_utc'])
                loc_hr = (t + timedelta(hours=timezone_offset_hours)).floor('H')
                cap_this_hour = hourly.loc[loc_hr, 'departure_capacity'] if loc_hr in hourly.index else takeoff_capacity
                slot_interval = 60 / max(1, int(cap_this_hour))
                to_reg.at[i, 'regulated_time_utc'] = t
                cur = t + timedelta(minutes=slot_interval)

            not_reg['regulated_time_utc'] = not_reg['predicted_event_time_utc']
            regulated_departures = pd.concat([to_reg, not_reg])
        else:
            st.success("Luồng DEP thông thoáng.")
            regulated_departures['regulated_time_utc'] = regulated_departures['predicted_event_time_utc']
    else:
        st.success("Không có DEP.")

    # C) Kết hợp & hậu xử lý
    final_df = pd.concat([regulated_arrivals, regulated_departures]).dropna(subset=['callsign'])
    final_df['atfm_delay_minutes'] = ((final_df['regulated_time_utc'] - final_df['predicted_event_time_utc']).dt.total_seconds() / 60.0).clip(lower=0)
    final_df['is_regulated'] = final_df['atfm_delay_minutes'] > 0.1

    tz = f'Etc/GMT-{timezone_offset_hours}'
    df_out = final_df.copy()
    df_out['regulated_time_local'] = pd.to_datetime(df_out['regulated_time_utc']).dt.tz_localize('UTC').dt.tz_convert(tz).dt.tz_localize(None)
    df_out['original_event_time_local'] = pd.to_datetime(df_out['original_event_time_utc']).dt.tz_localize('UTC').dt.tz_convert(tz).dt.tz_localize(None)

    def calc_ctot(r):
        if pd.isna(r['regulated_time_utc']) or not r['is_regulated']: return pd.NaT
        if r['flight_type'] == 'arrival':
            eet = pd.to_timedelta(r.get('origin_eet_to_vvts_minutes', 0), unit='m')
            return r['regulated_time_utc'] - eet
        return r['regulated_time_utc']

    df_out['ctot_utc'] = df_out.apply(calc_ctot, axis=1)
    df_out['ctot_new_local'] = pd.to_datetime(df_out['ctot_utc']).dt.tz_localize('UTC').dt.tz_convert(tz).dt.tz_localize(None).dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
    df_out['new_scheduled_time_local'] = df_out['regulated_time_local'].dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
    df_out['original_scheduled_time_local'] = pd.to_datetime(df_out['original_event_time_local']).dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')

    final_cols = get_empty_display_dataframe_schema().columns
    for c in final_cols:
        if c not in df_out.columns:
            df_out[c] = pd.NA

    st.success("Hoàn tất GDP 2 bước.")
    return df_out[list(final_cols)]

# ─────────────────────────────
# CTOT compliance simulation
# ─────────────────────────────
def simulate_ctot_compliance(regulated_df: pd.DataFrame):
    """
    Mô phỏng tuân thủ CTOT với dung sai [-5, +10] phút.
    Chỉ áp dụng lệch cho các chuyến bị điều tiết.
    """
    st.info("Mô phỏng tuân thủ CTOT (±5/10 phút)...")
    df = regulated_df.copy()

    df['actual_time_utc'] = df['regulated_time_utc']
    df['compliance_offset_minutes'] = 0
    df['slot_compliance'] = True

    idxs = df.index[df['is_regulated'] == True]
    rng = np.random.default_rng(7)
    offsets = rng.integers(-20, 21, size=len(idxs))  # rộng hơn dung sai để thấy vi phạm
    for ix, off in zip(idxs, offsets):
        df.at[ix, 'actual_time_utc'] = df.at[ix, 'regulated_time_utc'] + timedelta(minutes=int(off))
        df.at[ix, 'compliance_offset_minutes'] = int(off)
        df.at[ix, 'slot_compliance'] = (-5 <= int(off) <= 10)

    return df

# ─────────────────────────────
# GDP có chọn lọc (giữ API; làm sạch và nhất quán)
# ─────────────────────────────
def run_selective_gdp_simulation(pre_tactical_df: pd.DataFrame,
                                 takeoff_capacity: int,
                                 landing_capacity: int,
                                 capacity_events: list,
                                 timezone_offset_hours: int):
    st.info("Bắt đầu GDP có chọn lọc (dựa trên ARR overload)...")
    arr_pred = pre_tactical_df[pre_tactical_df['flight_type'] == 'arrival'].copy()
    if 'predicted_event_time_local' not in arr_pred.columns:
        arr_pred['predicted_event_time_local'] = arr_pred['predicted_event_time_utc'] + timedelta(hours=timezone_offset_hours)

    hourly_pred = arr_pred.groupby(arr_pred['predicted_event_time_local'].dt.floor('H')).size()
    if hourly_pred.empty:
        st.success("Không có ARR để đánh giá. Bỏ qua GDP có chọn lọc.")
        res = pre_tactical_df.copy()
        res['is_regulated'] = False
        res['atfm_delay_minutes'] = 0.0
        res['regulated_time_utc'] = res['predicted_event_time_utc']
        res['regulated_time_local'] = res['predicted_event_time_local']
        res['new_scheduled_time_local'] = res['regulated_time_local'].dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
        res['ctot_new_local'] = ''
        return res

    full_hours = pd.date_range(hourly_pred.index.min().floor('H'), hourly_pred.index.max().floor('H'), freq='H')
    demand_df = pd.DataFrame(index=full_hours)
    demand_df['predicted_demand'] = hourly_pred.reindex(full_hours, fill_value=0)
    demand_df['capacity'] = landing_capacity
    congested = demand_df[demand_df['predicted_demand'] > demand_df['capacity']].index

    if len(congested) == 0:
        st.success("Không phát hiện khung giờ tắc nghẽn ARR. Không cần GDP.")
        res = pre_tactical_df.copy()
        res['is_regulated'] = False
        res['atfm_delay_minutes'] = 0.0
        res['regulated_time_utc'] = res['predicted_event_time_utc']
        res['regulated_time_local'] = res['predicted_event_time_local']
        res['new_scheduled_time_local'] = res['regulated_time_local'].dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
        res['ctot_new_local'] = ''
        return res

    st.warning(f"Phát hiện {len(congested)} khung giờ ARR tắc nghẽn. Thực hiện GDP cho vùng thời gian này.")
    start_utc = congested.min() - timedelta(hours=timezone_offset_hours)
    end_utc = congested.max() + timedelta(hours=1) - timedelta(hours=timezone_offset_hours)

    flights_to_regulate = pre_tactical_df[
        (pre_tactical_df['predicted_event_time_utc'] >= start_utc) &
        (pre_tactical_df['predicted_event_time_utc'] < end_utc)
    ].copy()
    non_regulated = pre_tactical_df.drop(flights_to_regulate.index).copy()

    regulated = run_gdp_simulation_for_all_traffic(
        flights_to_regulate,
        takeoff_capacity,
        landing_capacity,
        capacity_events
    )

    # Gán mặc định cho phần còn lại
    non_regulated['is_regulated'] = False
    non_regulated['atfm_delay_minutes'] = 0.0
    non_regulated['regulated_time_utc'] = non_regulated['predicted_event_time_utc']
    non_regulated['regulated_time_local'] = non_regulated['predicted_event_time_local']
    non_regulated['new_scheduled_time_local'] = non_regulated['regulated_time_local'].dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
    non_regulated['ctot_new_local'] = ''

    final_df = pd.concat([regulated, non_regulated], ignore_index=True).sort_values('regulated_time_utc')
    st.success("Hoàn tất GDP có chọn lọc.")
    return final_df

# ─────────────────────────────
# UI & State
# ─────────────────────────────
if 'simulation_run' not in st.session_state:
    st.session_state.simulation_run = False
if 'regulated_flights_data' not in st.session_state:
    st.session_state.regulated_flights_data = get_empty_display_dataframe_schema()
if 'pre_tactical_demand_data' not in st.session_state:
    st.session_state.pre_tactical_demand_data = get_empty_display_dataframe_schema()

if 'initial_arrivals' not in st.session_state:
    st.session_state.initial_arrivals = pd.DataFrame()
if 'initial_departures' not in st.session_state:
    st.session_state.initial_departures = pd.DataFrame()
if 'takeoff_capacity' not in st.session_state:
    st.session_state.takeoff_capacity = VVTS_CONFIG['takeoff_capacity_hourly']
if 'landing_capacity' not in st.session_state:
    st.session_state.landing_capacity = VVTS_CONFIG['landing_capacity_hourly']
if 'reduced_capacity_events' not in st.session_state:
    st.session_state.reduced_capacity_events = []
if 'selected_date' not in st.session_state:
    st.session_state.selected_date = datetime.utcnow().date()

st.title("ATFM Simulation Dashboard - Sân bay Quốc tế Tân Sơn Nhất (VVTS)")
st.info(f"Dashboard mô phỏng ATFM tại VVTS, múi giờ **UTC+{VVTS_CONFIG['airport_timezone_offset_hours']}**.")

# ─────────────────────────────
# Sidebar config
# ─────────────────────────────
st.sidebar.header("Cấu hình Mô phỏng")
st.sidebar.markdown("---")

temp_flights_df, temp_eets_df = load_data()
if temp_flights_df is None or temp_flights_df.empty:
    st.error("Không thể tải dữ liệu. Kiểm tra CSV rồi chạy lại.")
    st.stop()

min_date_data = temp_flights_df['eobt_dt_local'].dt.date.min()
max_date_data = temp_flights_df['eobt_dt_local'].dt.date.max()
default_date_picker = st.session_state.selected_date
if not (min_date_data <= default_date_picker <= max_date_data):
    default_date_picker = min_date_data

st.session_state.selected_date = st.sidebar.date_input(
    "Chọn ngày dữ liệu:",
    value=default_date_picker,
    min_value=min_date_data,
    max_value=max_date_data,
    key="simulation_date_picker"
)
flights_df_for_selected_date = temp_flights_df[temp_flights_df['eobt_dt_local'].dt.date == st.session_state.selected_date].copy()
eets_df = temp_eets_df

st.sidebar.markdown("---")
st.sidebar.subheader("Năng lực Sân bay")
st.session_state.takeoff_capacity = st.sidebar.number_input(
    "Năng lực Cất cánh (ops/h):", min_value=0, max_value=100,
    value=st.session_state.takeoff_capacity, key="takeoff_cap_input"
)
st.session_state.landing_capacity = st.sidebar.number_input(
    "Năng lực Hạ cánh (ops/h):", min_value=0, max_value=100,
    value=st.session_state.landing_capacity, key="landing_cap_input"
)
if st.sidebar.button("Đặt lại năng lực mặc định"):
    st.session_state.takeoff_capacity = VVTS_CONFIG['takeoff_capacity_hourly']
    st.session_state.landing_capacity = VVTS_CONFIG['landing_capacity_hourly']
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("Kịch bản Giảm Năng lực (bất thường)")
st.sidebar.info("Năng lực trong sự kiện sẽ **ghi đè tổng ARR+DEP** nếu giờ nằm trong khoảng sự kiện.")

with st.sidebar.expander("Thêm Sự kiện Giảm Năng lực"):
    event_start_date = st.date_input("Ngày bắt đầu:", st.session_state.selected_date, key="event_start_date")
    event_start_time = st.time_input("Giờ bắt đầu:", time(9, 0), key="event_start_time")
    event_end_date = st.date_input("Ngày kết thúc:", st.session_state.selected_date, key="event_end_date")
    event_end_time = st.time_input("Giờ kết thúc:", time(12, 0), key="event_end_time")

    max_total = VVTS_CONFIG['takeoff_capacity_hourly'] + VVTS_CONFIG['landing_capacity_hourly']
    event_new_capacity = st.number_input("Năng lực mới (tổng ops/h):", min_value=0, max_value=max_total, value=min(30, max_total), key="event_new_capacity")

    if st.button("Thêm Sự kiện"):
        start_dt_local = datetime.combine(event_start_date, event_start_time)
        end_dt_local = datetime.combine(event_end_date, event_end_time)
        if start_dt_local >= end_dt_local:
            st.error("Thời gian kết thúc phải sau thời gian bắt đầu.")
        else:
            st.session_state.reduced_capacity_events.append({
                'start_time_local': start_dt_local,
                'end_time_local': end_dt_local,
                'start_time_utc': start_dt_local - timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours']),
                'end_time_utc': end_dt_local - timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours']),
                'new_capacity': event_new_capacity
            })
            st.success("Đã thêm sự kiện.")
            st.rerun()

if st.session_state.reduced_capacity_events:
    st.sidebar.markdown("##### Sự kiện đã thêm:")
    for i, ev in enumerate(st.session_state.reduced_capacity_events):
        st.sidebar.write(f"- {i+1}: {ev['start_time_local'].strftime('%H:%M %d/%m')} → {ev['end_time_local'].strftime('%H:%M %d/%m')} — Tổng năng lực: {ev['new_capacity']}")
    if st.sidebar.button("Xóa tất cả Sự kiện"):
        st.session_state.reduced_capacity_events = []
        st.rerun()
else:
    st.sidebar.info("Chưa có sự kiện giảm năng lực.")

st.sidebar.markdown("---")
if st.sidebar.button("Reset Dashboard (Bắt đầu lại)"):
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()

# ─────────────────────────────
# Initial schedules cho ngày được chọn
# ─────────────────────────────
initial_arrivals_df, initial_departures_df = calculate_initial_schedules(flights_df_for_selected_date, eets_df)
st.session_state.initial_arrivals = initial_arrivals_df
st.session_state.initial_departures = initial_departures_df

# ─────────────────────────────
# Tabs
# ─────────────────────────────
tab_demand_strategic, tab_pre_tactical, tab_gdp = st.tabs([
    "Demand & Strategic Data", "Pre-tactical Demand", "Tactical (GDP) Simulation Results"
])

# ─────────────────────────────
# TAB 1 — Demand & Strategic
# ─────────────────────────────
with tab_demand_strategic:
    st.header(f"Air Traffic Demand on VVTS (Ngày {st.session_state.selected_date.strftime('%d/%m/%Y')})")

    initial_arrivals_df['eldt_dt_local'] = initial_arrivals_df['eldt_dt_utc'] + timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours'])
    initial_departures_df['etot_dt_local'] = initial_departures_df['etot_dt_utc'] + timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours'])

    selected_date_full_hours = pd.date_range(
        start=datetime.combine(st.session_state.selected_date, time(0,0,0)),
        end=datetime.combine(st.session_state.selected_date, time(23,0,0)),
        freq='H'
    )
    full_demand_df = pd.DataFrame(index=selected_date_full_hours)

    hourly_arr = initial_arrivals_df.groupby(initial_arrivals_df['eldt_dt_local'].dt.floor('H')).size().reindex(full_demand_df.index, fill_value=0)
    hourly_dep = initial_departures_df.groupby(initial_departures_df['etot_dt_local'].dt.floor('H')).size().reindex(full_demand_df.index, fill_value=0)

    full_demand_df['arrival_demand'] = hourly_arr
    full_demand_df['departure_demand'] = hourly_dep
    full_demand_df['base_landing_capacity'] = st.session_state.landing_capacity
    full_demand_df['base_takeoff_capacity'] = st.session_state.takeoff_capacity
    full_demand_df['total_effective_capacity'] = full_demand_df['base_landing_capacity'] + full_demand_df['base_takeoff_capacity']

    for ev in st.session_state.reduced_capacity_events:
        m = (full_demand_df.index >= ev['start_time_local']) & (full_demand_df.index < ev['end_time_local'])
        full_demand_df.loc[m, 'total_effective_capacity'] = full_demand_df.loc[m, 'total_effective_capacity'].apply(
            lambda cap: min(cap, ev['new_capacity'])
        )

    full_demand_df['effective_landing_capacity_for_gdp'] = st.session_state.landing_capacity
    full_demand_df['is_landing_overload'] = full_demand_df['arrival_demand'] > full_demand_df['effective_landing_capacity_for_gdp']

    st.subheader("Airport Initial Demand")
    fig_initial = go.Figure()
    fig_initial.add_trace(go.Bar(x=full_demand_df.index, y=full_demand_df['departure_demand'], name='Nhu cầu Cất cánh', marker_color='blue'))
    fig_initial.add_trace(go.Bar(x=full_demand_df.index, y=full_demand_df['arrival_demand'], name='Nhu cầu Hạ cánh', marker_color='orange'))
    fig_initial.add_trace(go.Scatter(x=full_demand_df.index, y=full_demand_df['total_effective_capacity'], mode='lines', name='Capacity', line=dict(color='red', dash='dash', width=3)))
    fig_initial.update_layout(
        barmode='stack',
        title='Nhu cầu (Đến/Đi) so với Năng lực Tổng',
        xaxis_title=f'Thời gian (UTC+{VVTS_CONFIG["airport_timezone_offset_hours"]})',
        yaxis_title='Số ops',
        plot_bgcolor='rgba(0,0,0,0)',
        hovermode="x unified",
        xaxis_tickformat="%H:%M<br>%d/%m"
    )
    st.plotly_chart(fig_initial, use_container_width=True)

    if full_demand_df['is_landing_overload'].any():
        overload = full_demand_df[full_demand_df['is_landing_overload']]
        st.warning(f"**Phát hiện nguy cơ quá tải HẠ CÁNH tại {len(overload)} giờ.**")
        st.dataframe(
            overload[['arrival_demand', 'effective_landing_capacity_for_gdp']].rename(
                columns={'arrival_demand': 'Nhu cầu Hạ cánh', 'effective_landing_capacity_for_gdp': 'Năng lực Hạ cánh'}
            ),
            use_container_width=True
        )

        if st.button("Mô phỏng Ground Delay Programme", key="apply_gdp_button_demand_tab"):
            st.session_state.should_run_gdp = True
            st.session_state.active_tab = "Tactical (GDP) Simulation Results"
            st.rerun()
    else:
        st.success("Không phát hiện quá tải HẠ CÁNH. Không cần áp dụng GDP.")
        st.button("Áp dụng GDP cho Toàn bộ Lưu lượng", disabled=True, key="apply_gdp_button_demand_tab_disabled")

    st.subheader("Strategic Flight Data")

    # Lọc khung giờ
    time_options = [f"{h:02d}:00 - {h+1:02d}:00" for h in range(24)]
    time_options.insert(0, "Toàn bộ ngày")
    selected_time_frame = st.selectbox("Chọn khung giờ:", time_options, key="strategic_time_frame")

    all_initial_traffic = pd.concat([
        initial_arrivals_df.assign(event_time_local=initial_arrivals_df['eldt_dt_local'], movement_type_display='Arrival'),
        initial_departures_df.assign(event_time_local=initial_departures_df['etot_dt_local'], movement_type_display='Departure')
    ]).sort_values(by='event_time_local').reset_index(drop=True)

    if selected_time_frame == "Toàn bộ ngày":
        strategic = all_initial_traffic
    else:
        start_hour_str = selected_time_frame.split(' ')[0]
        end_hour_str = selected_time_frame.split(' ')[2]
        t0 = datetime.combine(st.session_state.selected_date, datetime.strptime(start_hour_str, '%H:%M').time())
        t1 = datetime.combine(st.session_state.selected_date, datetime.strptime(end_hour_str, '%H:%M').time())
        strategic = all_initial_traffic[(all_initial_traffic['event_time_local'] >= t0) & (all_initial_traffic['event_time_local'] < t1)]

    if not strategic.empty:
        with st.expander("Departures from VVTS"):
            st.subheader("Departure Flights from VVTS")
            dep = strategic[strategic['origin'] == 'VVTS'].copy()
            dep['EOBT_local_str'] = dep['eobt_dt_local'].dt.strftime('%Y-%m-%d %H:%M:%S')
            dep['ETOT_local_str'] = (dep['etot_dt_utc'] + timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours'])).dt.strftime('%Y-%m-%d %H:%M:%S')
            dep['ELDT_at_dest_dt_local'] = (dep['etot_dt_utc'] + dep['eet_from_vvts_delta'] + timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours']))
            dep['ELDT_local_str'] = dep['ELDT_at_dest_dt_local'].dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
            dep['EIBT_at_dest_dt_local'] = dep['ELDT_at_dest_dt_local'] + pd.to_timedelta(dep['dest_taxi_in_minutes'], unit='m')
            dep['EIBT_local_str'] = dep['EIBT_at_dest_dt_local'].dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
            dep = dep.reset_index(drop=True)
            dep['Order'] = dep.index + 1

            display_cols_dep = ['Order', 'callsign', 'EOBT_local_str', 'ETOT_local_str', 'ELDT_local_str', 'EIBT_local_str', 'destination', 'aircraft_type']
            st.dataframe(dep[display_cols_dep].rename(columns={
                'callsign': 'Flight', 'destination': 'Destination Airport', 'aircraft_type': 'Aircraft Type'
            }), use_container_width=True)
    else:
        st.info("Không có dữ liệu cho khung giờ này.")

# ─────────────────────────────
# TAB 2 — Pre-tactical
# ─────────────────────────────
with tab_pre_tactical:
    st.header(f"Pre-tactical Demand Data Analysis (Ngày {st.session_state.selected_date.strftime('%d/%m/%Y')})")

    if st.button("Tạo Dữ liệu Dự đoán Tiền Chiến thuật (Pre-tactical)", key="generate_pt_data_button"):
        all_initial_traffic_for_pt = pd.concat([
            initial_arrivals_df.assign(
                event_time_utc=initial_arrivals_df['eldt_dt_utc'],
                original_event_time_utc=initial_arrivals_df['eldt_dt_utc'],
                flight_type='arrival'
            ),
            initial_departures_df.assign(
                event_time_utc=initial_departures_df['etot_dt_utc'],
                original_event_time_utc=initial_departures_df['etot_dt_utc'],
                flight_type='departure'
            )
        ])

        # Bảo toàn schema chính
        needed_cols = list(set(all_initial_traffic_for_pt.columns.tolist() + ['event_time_utc', 'original_event_time_utc', 'flight_type']))
        all_initial_traffic_for_pt = all_initial_traffic_for_pt.reindex(columns=needed_cols)

        st.session_state.pre_tactical_demand_data = generate_pre_tactical_demand_data(all_initial_traffic_for_pt)
        st.success("Đã tạo dữ liệu Pre-tactical.")

    if not st.session_state.pre_tactical_demand_data.empty:
        col_forecast, col_period_pt, col_movement_pt = st.columns(3)
        chart_forecast_type = col_forecast.selectbox("Loại Dự báo:", ["Initial FPL Demand", "Pre-tactical Predicted Demand"], key="pt_forecast_type")
        chart_period_pt = col_period_pt.selectbox("Phạm vi thời gian:", ["1 Hour", "2 Hours", "3 Hours", "6 Hours", "Full Day"], index=4, key="pt_period")
        chart_movement_type_pt = col_movement_pt.selectbox("Loại lưu lượng:", ["Arrival", "Departure", "Total"], index=2, key="pt_movement")

        if chart_forecast_type == "Initial FPL Demand":
            df_for_chart_pt = pd.concat([
                initial_arrivals_df.assign(chart_event_time_local=initial_arrivals_df['eldt_dt_local'], flight_type='arrival'),
                initial_departures_df.assign(chart_event_time_local=initial_departures_df['etot_dt_local'], flight_type='departure')
            ])
            demand_col = 'chart_event_time_local'
        else:
            df_for_chart_pt = st.session_state.pre_tactical_demand_data.copy()
            demand_col = 'predicted_event_time_local'

        # Tính nhu cầu theo movement
        if demand_col in df_for_chart_pt.columns and not df_for_chart_pt[demand_col].isnull().all():
            if chart_movement_type_pt == "Arrival":
                hourly_demand_pt = df_for_chart_pt[df_for_chart_pt['flight_type'] == 'arrival'].groupby(df_for_chart_pt[demand_col].dt.floor('H')).size()
                ytitle = "Số lượt hạ cánh"; color = 'orange'; capacity_series = st.session_state.landing_capacity
                cap_name = "Năng lực Hạ cánh"
            elif chart_movement_type_pt == "Departure":
                hourly_demand_pt = df_for_chart_pt[df_for_chart_pt['flight_type'] == 'departure'].groupby(df_for_chart_pt[demand_col].dt.floor('H')).size()
                ytitle = "Số lượt cất cánh"; color = 'blue'; capacity_series = st.session_state.takeoff_capacity
                cap_name = "Năng lực Cất cánh"
            else:
                hourly_demand_pt = df_for_chart_pt.groupby(df_for_chart_pt[demand_col].dt.floor('H')).size()
                ytitle = "Số lượt cất/hạ cánh"; color = 'cornflowerblue'
                capacity_series = None; cap_name = "Năng lực Tổng cộng"
        else:
            st.warning("Không có dữ liệu hợp lệ để vẽ biểu đồ Pre-tactical.")
            hourly_demand_pt = pd.Series(0, index=pd.date_range(
                start=datetime.combine(st.session_state.selected_date, time(0,0,0)),
                end=datetime.combine(st.session_state.selected_date, time(23,0,0)), freq='H'))
            ytitle = "Số lượt cất/hạ cánh"; color = 'gray'; capacity_series = None; cap_name = "Năng lực"

        # Chuẩn hoá index theo 24h
        day_hours = pd.date_range(
            start=datetime.combine(st.session_state.selected_date, time(0,0,0)),
            end=datetime.combine(st.session_state.selected_date, time(23,0,0)),
            freq='H'
        )
        hourly_demand_pt = hourly_demand_pt.reindex(day_hours, fill_value=0)

        # Lọc theo period
        period_map = {"1 Hour": 1, "2 Hours": 2, "3 Hours": 3, "6 Hours": 6, "Full Day": 24}
        hours_to_display = period_map.get(chart_period_pt, 24)
        chart_start_time = datetime.combine(st.session_state.selected_date, time(0,0,0))
        chart_end_time = datetime.combine(st.session_state.selected_date, time(23,0,0)) + timedelta(minutes=59, seconds=59)
        if chart_period_pt != "Full Day":
            current_hour_slider = st.slider("Chọn giờ bắt đầu:", min_value=0, max_value=23, value=8, key="pt_start_hour_slider")
            chart_start_time = datetime.combine(st.session_state.selected_date, time(current_hour_slider, 0, 0))
            chart_end_time = chart_start_time + timedelta(hours=hours_to_display) - timedelta(seconds=1)

        idx = hourly_demand_pt.index[(hourly_demand_pt.index >= chart_start_time) & (hourly_demand_pt.index <= chart_end_time)]
        hourly_view = hourly_demand_pt.loc[idx]

        fig_pt = go.Figure()
        fig_pt.add_trace(go.Bar(x=hourly_view.index, y=hourly_view.values, name=f"{chart_movement_type_pt} Demand", marker_color=color))
        if capacity_series is not None:
            cap_series = pd.Series(capacity_series, index=hourly_view.index)
            fig_pt.add_trace(go.Scatter(x=cap_series.index, y=cap_series.values, mode='lines', name=cap_name, line=dict(color='red', dash='dash', width=3)))

        fig_pt.update_layout(
            title=f'Pre-tactical Forecast: {chart_forecast_type} — {chart_movement_type_pt}',
            xaxis_title=f'Thời gian (UTC+{VVTS_CONFIG["airport_timezone_offset_hours"]})',
            yaxis_title=ytitle,
            plot_bgcolor='rgba(0,0,0,0)',
            hovermode="x unified",
            xaxis_tickformat="%H:%M<br>%d/%m",
            xaxis_range=[chart_start_time, chart_end_time]
        )
        st.plotly_chart(fig_pt, use_container_width=True)

# ─────────────────────────────
# TAB 3 — GDP Results
# ─────────────────────────────
with tab_gdp:
    st.header(f"Tactical (GDP Simulation Results) (Ngày {st.session_state.selected_date.strftime('%d/%m/%Y')})")

    if st.button("Mô phỏng Ground Delay Programme", key="apply_gdp_button_main"):
        if st.session_state.pre_tactical_demand_data.empty:
            st.error("Vui lòng tạo Pre-tactical data ở Tab 2 trước.")
        else:
            with st.spinner("Đang chạy mô phỏng..."):
                # GDP 2 bước
                ideal = run_dual_pass_gdp_simulation(
                    st.session_state.pre_tactical_demand_data,
                    st.session_state.takeoff_capacity,
                    st.session_state.landing_capacity,
                    st.session_state.reduced_capacity_events,
                    VVTS_CONFIG['airport_timezone_offset_hours']
                )
                # Tuân thủ CTOT
                st.session_state.regulated_flights_data = simulate_ctot_compliance(ideal)

            st.session_state.simulation_run = True
            st.rerun()

    if st.session_state.simulation_run and not st.session_state.regulated_flights_data.empty:
        df_full = st.session_state.regulated_flights_data.copy()

        # Resample
        agg_opts = {'1 giờ': 'H', '30 phút': '30T', '15 phút': '15T'}
        selected_agg = st.radio("Chọn độ phân giải thời gian:", options=list(agg_opts.keys()), horizontal=True, index=0, key="agg_period_selector")
        freq = agg_opts[selected_agg]

        start_time = datetime.combine(st.session_state.selected_date, time(0, 0))
        end_time = datetime.combine(st.session_state.selected_date, time(23, 59))
        idx = pd.date_range(start=start_time, end=end_time, freq=freq)
        resampled = pd.DataFrame(index=idx)

        df_full['actual_time_local'] = df_full['actual_time_utc'] + timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours'])
        initial = df_full.dropna(subset=['predicted_event_time_local'])
        regulated = df_full.dropna(subset=['actual_time_local'])

        init_arr = initial[initial['flight_type'] == 'arrival'].set_index('predicted_event_time_local').resample(freq).size()
        init_dep = initial[initial['flight_type'] == 'departure'].set_index('predicted_event_time_local').resample(freq).size()
        reg_arr = regulated[regulated['flight_type'] == 'arrival'].set_index('actual_time_local').resample(freq).size()
        reg_dep = regulated[regulated['flight_type'] == 'departure'].set_index('actual_time_local').resample(freq).size()

        resampled['initial_arrival_demand'] = init_arr.reindex(idx, fill_value=0)
        resampled['initial_departure_demand'] = init_dep.reindex(idx, fill_value=0)
        resampled['regulated_arrival_demand'] = reg_arr.reindex(idx, fill_value=0)
        resampled['regulated_departure_demand'] = reg_dep.reindex(idx, fill_value=0)

        scaling = 1 if freq == 'H' else (2 if freq == '30T' else 4)
        resampled['scaled_total_capacity'] = (st.session_state.landing_capacity + st.session_state.takeoff_capacity) / scaling

        st.subheader("So sánh trực quan trước và sau khi áp dụng GDP")
        combined_init = resampled['initial_arrival_demand'] + resampled['initial_departure_demand']
        max_y = (combined_init.max() * 1.15) if combined_init.max() > 0 else 50

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("Trước khi áp dụng GDP")
            fig_before = go.Figure()
            fig_before.add_trace(go.Bar(x=resampled.index, y=resampled['initial_departure_demand'], name='Cất cánh', marker_color='#80B4E0'))
            fig_before.add_trace(go.Bar(x=resampled.index, y=resampled['initial_arrival_demand'], name='Hạ cánh', marker_color='#A0D498'))
            fig_before.add_trace(go.Scatter(x=resampled.index, y=resampled['scaled_total_capacity'], name='Năng lực', mode='lines', line=dict(color='red', dash='dash', width=2)))
            fig_before.update_layout(barmode='stack', yaxis_title='Số ops', plot_bgcolor='rgba(240,240,240,0.95)', hovermode="x unified", xaxis_tickformat="%H:%M", margin=dict(l=40, r=20, t=40, b=20), legend=dict(orientation="h", y=1.02, x=1), yaxis_range=[0, max_y])
            st.plotly_chart(fig_before, use_container_width=True)
        with col2:
            st.markdown("Sau khi áp dụng GDP")
            fig_after = go.Figure()
            fig_after.add_trace(go.Bar(x=resampled.index, y=resampled['regulated_departure_demand'], name='Cất cánh', marker_color='#005A9E'))
            fig_after.add_trace(go.Bar(x=resampled.index, y=resampled['regulated_arrival_demand'], name='Hạ cánh', marker_color='#2E8540'))
            fig_after.add_trace(go.Scatter(x=resampled.index, y=resampled['scaled_total_capacity'], name='Năng lực', mode='lines', line=dict(color='red', dash='dash', width=2)))
            fig_after.update_layout(barmode='stack', plot_bgcolor='rgba(240,240,240,0.95)', hovermode="x unified", xaxis_tickformat="%H:%M", margin=dict(l=40, r=20, t=40, b=20), legend=dict(orientation="h", y=1.02, x=1), yaxis_range=[0, max_y])
            st.plotly_chart(fig_after, use_container_width=True)

        # Bảng chi tiết & giám sát
        st.markdown("---")
        st.subheader("Chi tiết thay đổi CTOT của các chuyến bay")

        regulated_only = df_full[df_full['is_regulated'] == True].copy()
        regulated_only['atfm_delay_minutes'] = regulated_only['atfm_delay_minutes'].round(1)

        reg_arr_tbl = regulated_only[regulated_only['flight_type'] == 'arrival'].copy()
        reg_dep_tbl = regulated_only[regulated_only['flight_type'] == 'departure'].copy()

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("Arrivals")
            if not reg_arr_tbl.empty:
                reg_arr_tbl.sort_values('atfm_delay_minutes', ascending=False, inplace=True)
                cols = {'callsign':'Số hiệu','origin':'Sân bay đi','original_scheduled_time_local':'ELDT gốc','regulated_time_local':'CLDT mới','ctot_new_local':'CTOT yêu cầu','atfm_delay_minutes':'Phút trễ'}
                st.dataframe(reg_arr_tbl[list(cols.keys())].rename(columns=cols), use_container_width=True, hide_index=True)
                st.caption("ELDT: Giờ hạ cánh dự kiến; CLDT: Giờ hạ cánh tính toán; CTOT: Giờ cất cánh tính toán.")
            else:
                st.info("Không có ARR bị điều tiết.")
        with c2:
            st.markdown("Departures")
            if not reg_dep_tbl.empty:
                reg_dep_tbl.sort_values('atfm_delay_minutes', ascending=False, inplace=True)
                cols = {'callsign':'Số hiệu','destination':'Sân bay đến','original_scheduled_time_local':'ETOT gốc','regulated_time_local':'CTOT mới','atfm_delay_minutes':'Phút trễ'}
                st.dataframe(reg_dep_tbl[list(cols.keys())].rename(columns=cols), use_container_width=True, hide_index=True)
                st.caption("ETOT: Giờ cất cánh dự kiến; CTOT: Giờ cất cánh tính toán.")
            else:
                st.info("Không có DEP bị điều tiết.")

        st.markdown("---")
        st.subheader("Chuyến bay không tuân thủ CTOT")
        non_compliant = df_full[df_full['slot_compliance'] == False].copy()
        non_compliant['actual_time_local'] = df_full['actual_time_utc'] + timedelta(hours=VVTS_CONFIG['airport_timezone_offset_hours'])
        non_compliant['compliance_offset_minutes'] = non_compliant['compliance_offset_minutes'].astype(int)
        if not non_compliant.empty:
            cols = {'callsign':'Số hiệu','regulated_time_local':'CTOT yêu cầu','actual_time_local':'Giờ thực tế','compliance_offset_minutes':'Lệch (phút)'}
            st.dataframe(non_compliant[list(cols.keys())].rename(columns=cols), use_container_width=True, hide_index=True)
        else:
            st.info("Tất cả chuyến bay đã tuân thủ CTOT.")

        st.markdown("---")
        st.subheader("Thống kê chung")
        total_regulated = int(df_full['is_regulated'].sum())
        total_delay = float(df_full['atfm_delay_minutes'].sum())
        avg_delay = (total_delay / total_regulated) if total_regulated > 0 else 0.0
        non_comp_count = int((df_full['slot_compliance'] == False).sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Số chuyến bị điều tiết", f"{total_regulated}")
        m2.metric("Tổng phút trễ ATFM", f"{total_delay:,.0f} phút")
        m3.metric("Độ trễ trung bình", f"{avg_delay:.1f} phút/chuyến")
        m4.metric("Vi phạm CTOT", f"{non_comp_count}")

        st.subheader("Phân bố độ trễ ATFM")
        if not regulated_only.empty:
            delay_fig = go.Figure()
            delay_fig.add_trace(go.Histogram(x=regulated_only['atfm_delay_minutes'], nbinsx=20))
            delay_fig.update_layout(xaxis_title='Độ trễ (phút)', yaxis_title='Số chuyến bay', bargap=0.1)
            st.plotly_chart(delay_fig, use_container_width=True)
        else:
            st.info("Không có chuyến bị điều tiết để vẽ phân bố độ trễ.")

    elif st.session_state.simulation_run:
        st.info("Mô phỏng đã chạy nhưng không có dữ liệu hiển thị cho ngày đã chọn.")
    else:
        st.info("Hãy tạo Pre-tactical ở Tab 2 rồi chạy GDP để xem kết quả.")
