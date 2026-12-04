import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from ucqaoa.instance import Instance, legal_patterns


def test_legal_pattern_counts_for_the_six_units():
    # (min_up, min_down) of CC, STEAM 155, STEAM 76, CT 55, CT 20, STEAM 12
    params = [(8, 5), (8, 8), (8, 4), (3, 3), (1, 1), (4, 2)]
    counts = [len(legal_patterns(u, d, T=4)) for u, d in params]
    assert counts == [5, 5, 5, 6, 16, 5]
    assert int(np.prod(counts)) == 60000


def test_legal_patterns_respect_min_up():
    pats = legal_patterns(min_up=8, min_down=1, T=4)
    assert (0, 1, 0, 0) not in pats           # started, then stopped too early
    assert (0, 0, 1, 1) in pats               # started and stayed on


def test_instance_json_round_trip():
    inst = _toy_instance()
    clone = Instance.from_dict(inst.to_dict())
    assert clone.names == inst.names and clone.hours == inst.hours
    assert np.allclose(clone.D, inst.D) and np.allclose(clone.Pmax, inst.Pmax)
    assert np.allclose(clone.c0, inst.c0)


def _toy_instance():
    return Instance(
        description="toy", hours=[0, 1], rho=0.5, k=1.0, names=["a", "b"], types=["X", "Y"],
        D=np.array([5.0, 7.0]), R=np.array([0.5, 0.5]),
        Wmax=np.array([3.0, 3.0]), Wmin=np.array([0.0, 0.0]),
        Pmin=np.array([2.0, 1.0]), Pmax=np.array([6.0, 4.0]),
        RU=np.array([3.0, 3.0]), RD=np.array([3.0, 3.0]),
        SU=np.array([2.0, 1.0]), SD=np.array([2.0, 1.0]),
        UT=[1, 1], DT=[1, 1], S_cost=np.array([20.0, 4.0]),
        cost_curve=[[[2.0, 10.0], [6.0, 18.0]], [[1.0, 5.0], [4.0, 14.0]]],
    )
