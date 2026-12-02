"""Sanity tests: run with  python -m pytest -q  (under a minute)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cea_opt.augmecon import _non_dominated, augmecon2  # noqa: E402
from cea_opt.data import apply_scenario, load_instance  # noqa: E402
from cea_opt.experiments import external_only  # noqa: E402
from cea_opt.model import OBJECTIVES, CEAModel  # noqa: E402


@pytest.fixture(scope="module")
def inst():
    return load_instance()


@pytest.fixture(scope="module")
def solved(inst):
    m = CEAModel(inst)
    m.set_objective({"cost": 1.0})
    assert m.solve()
    return m


def test_demand_totals_match_input(inst):
    for c, total in inst.p["annual_demand_kg"].items():
        got = sum(v for (j, cc, t), v in inst.demand.items() if cc == c)
        assert got == pytest.approx(total, rel=1e-9)


def test_every_demand_is_met(inst, solved):
    for (j, c, t), d in inst.demand.items():
        local = sum(solved.x[i, j, c, t].solution_value() for i in inst.sites if (i, j, c, t) in solved.x)
        assert local + solved.e[j, c, t].solution_value() == pytest.approx(d, rel=1e-6, abs=1e-3)


def test_objectives_equal_sum_of_parts(solved):
    sol = solved.extract()
    for k, key in [("cost", "cost_breakdown"), ("ghg", "ghg_breakdown"), ("water", "water_breakdown")]:
        assert sum(sol[key].values()) == pytest.approx(sol["objectives"][k], rel=1e-9)


def test_shipments_never_exceed_production(inst, solved):
    sol = solved.extract()
    for i in inst.sites:
        produced = sum(v for k, v in sol["production_kg"].items() if k.startswith(i + "|"))
        shipped = sum(v for k, v in sol["shipments_kg"].items() if k.startswith(i + "|"))
        assert shipped <= produced * (1 + 1e-6) + 1e-3


def test_external_only_matches_hand_calculation(inst):
    m = CEAModel(inst)
    ref = external_only(m)
    cost = sum(d * inst.ext[c, t]["cost"] for (j, c, t), d in inst.demand.items())
    ghg = sum(d * inst.ext[c, t]["ghg"] for (j, c, t), d in inst.demand.items())
    assert ref["objectives"]["cost"] == pytest.approx(cost, rel=1e-6)
    assert ref["objectives"]["ghg"] == pytest.approx(ghg, rel=1e-6)
    assert ref["open_sites"] == []


def test_local_network_is_cheaper_than_external_only(inst, solved):
    m = CEAModel(inst)
    ref = external_only(m)
    assert solved.objective_values()["cost"] < ref["objectives"]["cost"]


def test_no_waste_heat_scenario_removes_wh(inst):
    sc = apply_scenario(inst, {"_disable_waste_heat": True})
    m = CEAModel(sc)
    assert not any(k == "WH" for (_, k) in m.z)


def test_augmecon_front_is_non_dominated(inst):
    m = CEAModel(inst, rel_gap=1e-5)
    res = augmecon2(m, constrained=("ghg",), grid={"ghg": 3}, keep_solutions=False, log=lambda *_: None)
    arr = np.array([[p[k] for k in ("cost", "ghg")] for p in res["front"]])
    assert len(arr) >= 2
    for a in range(len(arr)):
        for b in range(len(arr)):
            if a != b:
                assert not (np.all(arr[b] <= arr[a]) and np.any(arr[b] < arr[a] - 1e-3))
    # the payoff-table ideal is never beaten by any front point
    for k in ("cost", "ghg"):
        assert arr[:, ("cost", "ghg").index(k)].min() >= res["ideal"][k] * (1 - 1e-4)


def test_non_dominated_filter():
    pts = [{"cost": 1, "ghg": 5, "water": 1}, {"cost": 2, "ghg": 4, "water": 1},
           {"cost": 2, "ghg": 5, "water": 1}, {"cost": 1, "ghg": 5, "water": 1}]
    front = _non_dominated(pts, OBJECTIVES)
    assert len(front) == 2
