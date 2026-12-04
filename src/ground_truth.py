"""Exact ground truth: for a fixed on/off schedule an LP finds the cheapest valid dispatch.

A schedule u is an array of shape (N, T) with entries 0/1 (rows = units, columns = hours).
Its string form ("bits") lists unit 0's T hours first, then unit 1's, and so on.
"""
import itertools
import time

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .instance import legal_patterns


def bits_of(u):
    """Schedule array (N, T) -> string of N*T characters (qubit index = unit * T + hour_index)."""
    return "".join(str(int(x)) for x in np.asarray(u).flatten())


def grid_of(bits, N, T):
    """String of N*T characters -> schedule array (N, T)."""
    return np.array(list(bits), dtype=int).reshape(N, T)


class Judge:
    """Scores schedules exactly. Build once per instance, then call solve() many times."""

    def __init__(self, inst):
        self.inst = inst
        N, T = inst.N, inst.T
        # One LP unknown per (unit, hour, cost segment): extra MW produced above P_min in that segment.
        self.cols = {}
        c_obj, Lvec, own_i, own_t = [], [], [], []
        for i in range(N):
            for t in range(T):
                self.cols[(i, t)] = []
                for L, m in zip(inst.seg_len[i], inst.seg_slope[i]):
                    self.cols[(i, t)].append(len(c_obj))
                    c_obj.append(m); Lvec.append(L); own_i.append(i); own_t.append(t)
        self.c_obj, self.Lvec = np.array(c_obj), np.array(Lvec)
        self.own_i, self.own_t = np.array(own_i), np.array(own_t)
        self.nvar = len(c_obj)

    def solve(self, u):
        """Cheapest valid dispatch for schedule u. Returns None if infeasible, else a dict."""
        inst, N, T = self.inst, self.inst.N, self.inst.T
        u = np.asarray(u, dtype=float)
        u_prev = np.hstack([np.zeros((N, 1)), u[:, :-1]])    # state in the previous hour (before hour 0: all off)
        v = u * (1 - u_prev)                                 # startup indicator
        w = u_prev * (1 - u)                                 # shutdown indicator
        ub = self.Lvec * u[self.own_i, self.own_t]           # a unit that is off cannot produce extra MW
        A, b = [], []
        for t in range(T):
            row = np.zeros(self.nvar)
            for i in range(N):
                row[self.cols[(i, t)]] = 1.0                 # total extra MW over all units in hour t
            base_min = (inst.Pmin * u[:, t]).sum()           # MW already produced at P_min by units that are on
            A.append(-row); b.append(-(inst.D[t] - inst.Wmax[t] - base_min))                    # thermal >= D - Wmax
            A.append(row);  b.append(inst.D[t] - inst.Wmin[t] - base_min)                       # thermal <= D - Wmin
            A.append(row);  b.append((inst.Pmax * u[:, t]).sum() - inst.R[t] - base_min)        # reserve headroom
        for i in range(N):
            for t in range(T):
                row = np.zeros(self.nvar)
                row[self.cols[(i, t)]] += 1.0
                if t > 0:
                    row[self.cols[(i, t - 1)]] -= 1.0
                pu = u_prev[i, t]
                A.append(row)
                b.append(inst.RU[i] * pu + inst.SU[i] * v[i, t] - inst.Pmin[i] * (u[i, t] - pu))          # ramp up
                if t > 0:
                    A.append(-row)
                    b.append(inst.RD[i] * u[i, t] + inst.SD[i] * w[i, t]
                             - inst.Pmin[i] * (u[i, t - 1] - u[i, t]))                                    # ramp down
        res = linprog(self.c_obj, A_ub=np.array(A), b_ub=np.array(b),
                      bounds=np.column_stack([np.zeros(self.nvar), ub]), method="highs")
        if res.status != 0:
            return None
        p = np.zeros((N, T))
        for i in range(N):
            for t in range(T):
                p[i, t] = inst.Pmin[i] * u[i, t] + res.x[self.cols[(i, t)]].sum()
        run = res.fun + (inst.c0[:, None] * u).sum()         # fuel cost: fixed part at P_min plus extra segments
        start = (inst.S_cost[:, None] * v).sum()             # cold startup cost for every start
        curtail = inst.Wmax - (inst.D - p.sum(axis=0))       # renewable ceiling minus renewable actually used
        return {"cost": run + start, "run_cost": run, "start_cost": start, "p": p, "curtail": curtail}

    def passes_power_rules(self, u):
        """Cheap necessary checks before calling the LP."""
        inst = self.inst
        for t in range(inst.T):
            x = u[:, t]
            if (inst.Pmax * x).sum() < inst.D[t] + inst.R[t] - inst.Wmax[t]: return False   # enough capacity
            if (inst.Pmin * x).sum() > inst.D[t] - inst.Wmin[t]:            return False   # minimums fit under demand
            if ((inst.Pmax - inst.Pmin) * x).sum() < inst.R[t]:             return False   # reserve room
            if t == 0 and (inst.SU * x).sum() < inst.D[t] - inst.Wmax[t]:   return False   # first hour: startup limits
        return True

    def rank_all(self, verbose=True):
        """Enumerate every legal schedule, filter, solve the LP, and rank by true cost.

        Returns (table, store): a DataFrame sorted by cost and a dict bits -> LP solution.
        """
        inst = self.inst
        pats = [legal_patterns(inst.UT[i], inst.DT[i], inst.T) for i in range(inst.N)]
        if verbose:
            print("legal patterns per unit:", [len(p) for p in pats],
                  "-> legal schedules:", int(np.prod([len(p) for p in pats])))
        t0 = time.time()
        cands = []
        for combo in itertools.product(*pats):
            u = np.array(combo)
            if self.passes_power_rules(u):
                cands.append(u)
        if verbose:
            print("candidates passing the power rules:", len(cands), f"({time.time() - t0:.1f} s)")
        t0 = time.time()
        rows, store = [], {}
        for u in cands:
            sol = self.solve(u)
            if sol is None:
                continue
            bits = bits_of(u)
            rows.append({"bits": bits, "cost": sol["cost"], "run_cost": sol["run_cost"],
                         "start_cost": sol["start_cost"], "curtail_MWh": sol["curtail"].sum()})
            store[bits] = sol
        table = pd.DataFrame(rows).sort_values("cost").reset_index(drop=True)
        if verbose:
            print("LP-feasible schedules:", len(table), f"({time.time() - t0:.1f} s)")
        return table, store
