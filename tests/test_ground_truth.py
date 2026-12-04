import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_instance import _toy_instance
from ucqaoa.ground_truth import Judge, bits_of, grid_of
from ucqaoa.instance import load_instance


def brute_force_cost(inst, u, step=0.5):
    """Independent check: search dispatch on a grid with plain loops, no LP. Returns None if infeasible."""
    N, T = inst.N, inst.T
    levels = []
    for i in range(N):
        per_hour = []
        for t in range(T):
            if u[i, t] == 0:
                per_hour.append([0.0])
            else:
                per_hour.append(list(np.arange(inst.Pmin[i], inst.Pmax[i] + 1e-9, step)))
        levels.append(per_hour)
    best = None
    choices = [levels[i][t] for i in range(N) for t in range(T)]
    for flat in itertools.product(*choices):
        p = np.array(flat).reshape(N, T)
        ok = True
        for t in range(T):
            S = p[:, t].sum()
            if S < inst.D[t] - inst.Wmax[t] - 1e-9 or S > inst.D[t] - inst.Wmin[t] + 1e-9:
                ok = False; break
            if (inst.Pmax * u[:, t]).sum() - S < inst.R[t] - 1e-9:
                ok = False; break
        if not ok:
            continue
        cost = 0.0
        for i in range(N):
            for t in range(T):
                u_prev = u[i, t - 1] if t > 0 else 0
                p_prev = p[i, t - 1] if t > 0 else 0.0
                v = u[i, t] * (1 - u_prev)
                w = u_prev * (1 - u[i, t])
                if p[i, t] - p_prev > inst.RU[i] * u_prev + inst.SU[i] * v + 1e-9:
                    ok = False
                if t > 0 and p_prev - p[i, t] > inst.RD[i] * u[i, t] + inst.SD[i] * w + 1e-9:
                    ok = False
                if u[i, t]:
                    pts = np.array(inst.cost_curve[i])
                    cost += np.interp(p[i, t], pts[:, 0], pts[:, 1])
                cost += inst.S_cost[i] * v
        if ok and (best is None or cost < best):
            best = cost
    return best


def test_lp_matches_brute_force_on_toy():
    inst = _toy_instance()
    judge = Judge(inst)
    n_feasible = 0
    for flat in itertools.product([0, 1], repeat=inst.N * inst.T):
        u = np.array(flat).reshape(inst.N, inst.T)
        bf = brute_force_cost(inst, u)
        sol = judge.solve(u)
        if bf is None:
            assert sol is None, f"LP found a solution brute force did not: {bits_of(u)}"
        else:
            n_feasible += 1
            assert sol is not None, f"LP missed a feasible schedule: {bits_of(u)}"
            assert abs(sol["cost"] - bf) < 1e-6, (bits_of(u), sol["cost"], bf)
    assert n_feasible > 0


def test_all_off_is_infeasible_when_net_load_is_positive():
    inst = _toy_instance()
    assert Judge(inst).solve(np.zeros((inst.N, inst.T))) is None


def test_bits_round_trip():
    u = np.array([[1, 0, 1, 1], [0, 0, 1, 0]])
    assert (grid_of(bits_of(u), 2, 4) == u).all()


def _find_instance_file():
    for p in [ROOT / "data" / "instance_h36_39_N6.json", ROOT / "notebooks" / "instance_h36_39_N6.json"]:
        if p.exists():
            return p
    return None


@pytest.mark.skipif(_find_instance_file() is None, reason="frozen instance file not found")
def test_regression_numbers_of_the_frozen_instance():
    """The numbers we verified by hand before the refactor must not change."""
    inst = load_instance(_find_instance_file())
    assert abs(inst.k - 0.24518) < 1e-4
    table, store = Judge(inst).rank_all(verbose=False)
    assert len(table) == 1248
    assert abs(table.loc[0, "cost"] - 82902.1) < 0.1
    assert table.loc[0, "bits"] == "111111110000000010001111"
