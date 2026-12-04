"""Build, scale and freeze the unit-commitment instance.

Qubit convention used everywhere: qubit index a = unit * T + hour_index (unit-major),
so a schedule is a string of N*T characters, the first T for unit 0, and so on.
"""
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

KEEP_TECH = ("PV", "RTPV", "WIND")      # renewable technologies used in this project (solar + wind)
UNIT_COLS = ["P_min", "P_max", "ramp_startup", "ramp_up", "min_up_time", "min_down_time",
             "cost_at_pmin", "avg_cost_pmax", "cold_start_cost"]


# --------------------------------------------------------------------------- series and units
def window_series(system_df, renewable_df, hours, keep=KEEP_TECH):
    """Demand D, reserve R, solar+wind ceiling W_max and floor W_min (MW) for the chosen hours.

    Also returns `need` = D + R - W_max, the thermal capacity the whole fleet must provide.
    """
    ren = renewable_df.copy()
    ren["tech"] = ren["generator"].str.split("_").str[1]       # ids look like 101_PV_1
    ren = ren[ren["tech"].isin(keep)]
    by_hour = ren.groupby("period").agg(W_max=("P_max", "sum"), W_min=("P_min", "sum"))
    base = system_df.set_index("period")[["demand", "reserve"]].join(by_hour)
    base = base.loc[list(hours)].rename(columns={"demand": "D", "reserve": "R"})
    base["need"] = base["D"] + base["R"] - base["W_max"]
    return base


def unit_table(thermal_df, cost_df, startup_df):
    """Thermal units with cost summaries. Must-run units are dropped (not decisions).

    cold_start_cost is the most expensive startup tier, because every unit starts from OFF.
    """
    th = thermal_df.copy()
    th["type"] = [g.split("_")[1] for g in th.index]
    th["cost_at_pmin"] = cost_df[cost_df["point"] == 0].set_index("generator")["cost"]
    last = cost_df.sort_values("point").groupby("generator").last()
    th["avg_cost_pmax"] = last["cost"] / last["power_MW"]          # $ per MWh at full output
    th["cold_start_cost"] = startup_df.sort_values("lag").groupby("generator").last()["startup_cost"]
    return th[th["must_run"] != 1]


def pick_median_units(th, types=("CC", "STEAM", "CT"), per_type=2):
    """First attempt: per type, the units whose P_max is closest to the type's median."""
    chosen = []
    for typ in types:
        sub = th[th["type"] == typ]
        chosen += list((sub["P_max"] - sub["P_max"].median()).abs().sort_values().index[:per_type])
    return th.loc[chosen]


def pick_units(th, wanted):
    """wanted = [(type, P_max), ...]. Takes the first unit by name for each size."""
    chosen = []
    for typ, pm in wanted:
        pool = th[(th["type"] == typ) & (th["P_max"] == pm)].sort_index()
        chosen.append(pool.index[0])
    return th.loc[chosen]


# --------------------------------------------------------------------------- legal patterns
def legal_patterns(min_up, min_down, T=4):
    """On/off patterns over T hours for one unit that starts OFF and respects min up/down in the window."""
    min_up, min_down = int(min_up), int(min_down)
    out = []
    for pat in itertools.product([0, 1], repeat=T):
        prev = (0,) + pat                      # prev[t] = state before hour t (prev[0] = all off)
        ok = True
        for t in range(T):
            if pat[t] == 1 and prev[t] == 0:   # a start: must stay on for min_up hours
                ok &= all(pat[k] == 1 for k in range(t, min(T, t + min_up)))
            if pat[t] == 0 and prev[t] == 1:   # a stop: must stay off for min_down hours
                ok &= all(pat[k] == 0 for k in range(t, min(T, t + min_down)))
        if ok:
            out.append(pat)
    return out


# --------------------------------------------------------------------------- scaling and difficulty
def scale_series(base, units, rho):
    """Scale D, R, W_max, W_min by one factor k so that the peak thermal need is rho * (subset capacity)."""
    cap = float(units["P_max"].sum())
    k = rho * cap / float(base["need"].max())
    sc = base[["D", "R", "W_max", "W_min"]] * k
    sc["need"] = sc["D"] + sc["R"] - sc["W_max"]
    return float(k), sc


def hourly_pattern_counts(base, units, rho):
    """For each hour alone: how many of the 2^N on/off patterns pass the power rules (U), (L), (M)."""
    k, sc = scale_series(base, units, rho)
    pmin, pmax, su = units["P_min"].values, units["P_max"].values, units["ramp_startup"].values
    hours = list(base.index)
    rows = []
    for t, hour in enumerate(hours):
        n_ok, n_ok_start = 0, 0
        for u in itertools.product([0, 1], repeat=len(units)):
            u = np.array(u)
            U = (pmax * u).sum() >= sc.loc[hour, "need"]                       # enough capacity
            L = (pmin * u).sum() <= sc.loc[hour, "D"] - sc.loc[hour, "W_min"]  # minimums fit under demand
            M = ((pmax - pmin) * u).sum() >= sc.loc[hour, "R"]                 # spare room for reserve
            ok = bool(U and L and M)
            n_ok += ok
            if t == 0:   # first hour: everything starts from off, output limited by the startup ramp
                n_ok_start += ok and (su * u).sum() >= sc.loc[hour, "D"] - sc.loc[hour, "W_max"]
        rows.append({"hour": hour, "scaled_need_MW": round(sc.loc[hour, "need"], 1),
                     "feasible_patterns": n_ok,
                     "with_startup_limit": n_ok_start if t == 0 else None})
    info = {"k": k, "capacity": float(pmax.sum()), "startup_limit_sum": float(su.sum()),
            "patterns_per_hour": 2 ** len(units)}
    return pd.DataFrame(rows), info


def passes_power_rules(u, sc, pmin, pmax, su, hours):
    """Quick necessary checks on a schedule u of shape (N, T), given scaled series sc (one row per hour)."""
    for t, hour in enumerate(hours):
        x = u[:, t]
        if (pmax * x).sum() < sc.loc[hour, "D"] + sc.loc[hour, "R"] - sc.loc[hour, "W_max"]:
            return False                                                       # enough capacity
        if (pmin * x).sum() > sc.loc[hour, "D"] - sc.loc[hour, "W_min"]:
            return False                                                       # minimums fit under demand
        if ((pmax - pmin) * x).sum() < sc.loc[hour, "R"]:
            return False                                                       # reserve room
        if t == 0 and (su * x).sum() < sc.loc[hour, "D"] - sc.loc[hour, "W_max"]:
            return False                                                       # first hour: startup limits
    return True


def joint_count(base, units, rho):
    """Count full-window schedules (legal min up/down in every unit) that pass the power rules."""
    k, sc = scale_series(base, units, rho)
    hours = list(base.index)
    T = len(hours)
    pats = [legal_patterns(r.min_up_time, r.min_down_time, T) for r in units.itertuples()]
    pmin, pmax, su = units["P_min"].values, units["P_max"].values, units["ramp_startup"].values
    count, total = 0, 0
    for combo in itertools.product(*pats):
        total += 1
        count += passes_power_rules(np.array(combo), sc, pmin, pmax, su, hours)
    return total, count


# --------------------------------------------------------------------------- the instance object
def curve_to_segments(name, pts, pmin, pmax):
    """Cost curve points [[mw, cost], ...] -> (cost at P_min, segment lengths, segment slopes)."""
    assert abs(pts[0][0] - pmin) < 1e-6 and abs(pts[-1][0] - pmax) < 1e-6, f"{name}: curve must span P_min..P_max"
    lengths = [b[0] - a[0] for a, b in zip(pts[:-1], pts[1:])]
    slopes = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(pts[:-1], pts[1:])]
    assert all(y >= x - 1e-9 for x, y in zip(slopes[:-1], slopes[1:])), f"{name}: cost curve not convex"
    return float(pts[0][1]), lengths, slopes


@dataclass
class Instance:
    """Everything the later code needs. Arrays have one entry per unit (or per hour)."""
    description: str
    hours: list            # e.g. [36, 37, 38, 39]
    rho: float             # loading target used for scaling
    k: float               # common scaling factor
    names: list
    types: list
    D: np.ndarray          # demand (MW), per hour
    R: np.ndarray          # reserve (MW), per hour
    Wmax: np.ndarray       # solar+wind ceiling (MW), per hour
    Wmin: np.ndarray       # solar+wind must-take floor (MW), per hour
    Pmin: np.ndarray
    Pmax: np.ndarray
    RU: np.ndarray         # ramp-up limit (MW per hour)
    RD: np.ndarray
    SU: np.ndarray         # startup ramp limit
    SD: np.ndarray         # shutdown ramp limit
    UT: list               # min up-time (hours)
    DT: list               # min down-time (hours)
    S_cost: np.ndarray     # cold startup cost ($)
    cost_curve: list       # per unit: [[mw, cost], ...]
    c0: np.ndarray = field(init=False)          # cost at P_min ($)
    seg_len: list = field(init=False)           # per unit: segment lengths (MW)
    seg_slope: list = field(init=False)         # per unit: segment slopes ($/MW)

    def __post_init__(self):
        c0, lens, slopes = [], [], []
        for i, n in enumerate(self.names):
            c, L, m = curve_to_segments(n, self.cost_curve[i], self.Pmin[i], self.Pmax[i])
            c0.append(c); lens.append(L); slopes.append(m)
        self.c0, self.seg_len, self.seg_slope = np.array(c0), lens, slopes

    @property
    def N(self):
        return len(self.names)

    @property
    def T(self):
        return len(self.hours)

    # ---- JSON round trip (same file format as the notebook version) ----
    def to_dict(self):
        return {
            "description": self.description,
            "hours": [int(h) for h in self.hours],
            "rho": float(self.rho),
            "k": float(self.k),
            "series": {int(h): {"D": float(self.D[t]), "R": float(self.R[t]),
                                "W_max": float(self.Wmax[t]), "W_min": float(self.Wmin[t])}
                       for t, h in enumerate(self.hours)},
            "units": {n: {
                "type": self.types[i],
                "P_min": float(self.Pmin[i]), "P_max": float(self.Pmax[i]),
                "ramp_up": float(self.RU[i]), "ramp_down": float(self.RD[i]),
                "ramp_startup": float(self.SU[i]), "ramp_shutdown": float(self.SD[i]),
                "min_up": int(self.UT[i]), "min_down": int(self.DT[i]),
                "cold_start_cost": float(self.S_cost[i]),
                "cost_curve": [[float(m), float(c)] for m, c in self.cost_curve[i]],
            } for i, n in enumerate(self.names)},
        }

    @classmethod
    def from_dict(cls, d):
        hours = [int(h) for h in d["hours"]]
        ser = {int(h): v for h, v in d["series"].items()}
        names = list(d["units"].keys())
        U = d["units"]
        arr = lambda key: np.array([U[n][key] for n in names], dtype=float)
        return cls(
            description=d["description"], hours=hours, rho=d["rho"], k=d["k"],
            names=names, types=[U[n]["type"] for n in names],
            D=np.array([ser[h]["D"] for h in hours]), R=np.array([ser[h]["R"] for h in hours]),
            Wmax=np.array([ser[h]["W_max"] for h in hours]), Wmin=np.array([ser[h]["W_min"] for h in hours]),
            Pmin=arr("P_min"), Pmax=arr("P_max"),
            RU=arr("ramp_up"), RD=arr("ramp_down"), SU=arr("ramp_startup"), SD=arr("ramp_shutdown"),
            UT=[int(U[n]["min_up"]) for n in names], DT=[int(U[n]["min_down"]) for n in names],
            S_cost=arr("cold_start_cost"),
            cost_curve=[U[n]["cost_curve"] for n in names],
        )


def build_instance(base, units, rho, cost_df,
                   description="UC instance: solar+wind only, all units OFF before the first hour, common scaling factor k"):
    """Scale the window series to the chosen units and package everything into an Instance."""
    k, sc = scale_series(base, units, rho)
    hours = [int(h) for h in base.index]
    curves = []
    for name in units.index:
        pts = cost_df[cost_df["generator"] == name].sort_values("point")
        curves.append([[float(m), float(c)] for m, c in zip(pts["power_MW"], pts["cost"])])
    col = lambda c: units[c].values.astype(float)
    return Instance(
        description=description, hours=hours, rho=float(rho), k=k,
        names=list(units.index), types=list(units["type"]),
        D=sc["D"].values, R=sc["R"].values, Wmax=sc["W_max"].values, Wmin=sc["W_min"].values,
        Pmin=col("P_min"), Pmax=col("P_max"),
        RU=col("ramp_up"), RD=col("ramp_down"), SU=col("ramp_startup"), SD=col("ramp_shutdown"),
        UT=[int(x) for x in units["min_up_time"]], DT=[int(x) for x in units["min_down_time"]],
        S_cost=col("cold_start_cost"), cost_curve=curves,
    )


def save_instance(inst, path):
    with open(Path(path), "w") as f:
        json.dump(inst.to_dict(), f, indent=2)


def load_instance(path):
    with open(Path(path), "r") as f:
        return Instance.from_dict(json.load(f))
