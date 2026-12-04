"""Load the PGLib-UC style JSON dataset into tidy pandas tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def classify_renewable(gen_id):
    """Technology label from a generator id such as '101_PV_1' or '118_RTPV_9'."""
    if "WIND" in gen_id:
        return "Wind"
    elif "PV" in gen_id:          # also catches rooftop PV (RTPV)
        return "Solar PV"
    elif "HYDRO" in gen_id:
        return "Hydro"
    else:
        return "Other"


def load_dataset(path):
    """Read the JSON file and return a dict of tables.

    Keys: raw (the JSON dict), system, thermal, cost, startup, renewable.
      system     one row per hour: demand, reserve, and renewable availability by technology
      thermal    one row per thermal unit (limits, ramps, min up/down, initial state)
      cost       piecewise-linear production cost points per thermal unit
      startup    startup cost tiers (by hours off) per thermal unit
      renewable  one row per (hour, renewable unit): P_min, P_max, technology
    """
    with open(Path(path), "r") as f:
        data = json.load(f)
    T = data["time_periods"]

    system_df = pd.DataFrame({
        "period": np.arange(T),
        "demand": data["demand"],
        "reserve": data["reserves"],
    })
    system_df["demand_plus_reserve"] = system_df["demand"] + system_df["reserve"]

    thermal_records = []
    for gen_id, gen in data["thermal_generators"].items():
        thermal_records.append({
            "generator": gen_id,
            "must_run": gen.get("must_run"),
            "P_min": gen.get("power_output_minimum"),
            "P_max": gen.get("power_output_maximum"),
            "ramp_up": gen.get("ramp_up_limit"),
            "ramp_down": gen.get("ramp_down_limit"),
            "ramp_startup": gen.get("ramp_startup_limit"),
            "ramp_shutdown": gen.get("ramp_shutdown_limit"),
            "min_up_time": gen.get("time_up_minimum"),
            "min_down_time": gen.get("time_down_minimum"),
            "initial_output": gen.get("power_output_t0"),
            "initial_status": gen.get("unit_on_t0"),
            "initial_time_up": gen.get("time_up_t0"),
            "initial_time_down": gen.get("time_down_t0"),
        })
    thermal_df = pd.DataFrame(thermal_records).set_index("generator")

    cost_records = []
    for gen_id, gen in data["thermal_generators"].items():
        for point_number, point in enumerate(gen.get("piecewise_production", [])):
            cost_records.append({
                "generator": gen_id,
                "point": point_number,
                "power_MW": point["mw"],
                "cost": point["cost"],
            })
    cost_df = pd.DataFrame(cost_records)

    startup_records = []
    for gen_id, gen in data["thermal_generators"].items():
        for tier in gen.get("startup", []):
            startup_records.append({
                "generator": gen_id,
                "lag": tier["lag"],
                "startup_cost": tier["cost"],
            })
    startup_df = pd.DataFrame(startup_records)

    renewable_records = []
    for gen_id, gen in data["renewable_generators"].items():
        p_min = gen["power_output_minimum"]
        p_max = gen["power_output_maximum"]
        for t in range(T):
            renewable_records.append({
                "period": t,
                "generator": gen_id,
                "P_min": p_min[t],
                "P_max": p_max[t],
            })
    renewable_df = pd.DataFrame(renewable_records)
    renewable_df["type"] = renewable_df["generator"].apply(classify_renewable)

    # renewable availability by technology, merged into the system table
    renewable_summary = (
        renewable_df.groupby(["period", "type"])["P_max"].sum().unstack(fill_value=0)
    )
    renewable_summary["total_renewable"] = renewable_summary.sum(axis=1)
    system_df = system_df.merge(renewable_summary, left_on="period", right_index=True, how="left")

    return {
        "raw": data,
        "system": system_df,
        "thermal": thermal_df,
        "cost": cost_df,
        "startup": startup_df,
        "renewable": renewable_df,
    }
