"""Experiments: 3-objective Pareto front, scenario analysis and a scaling test.
Every result is written to ./results (CSV / JSON) so the figures and README can be rebuilt."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .augmecon import augmecon2, compromise
from .data import apply_scenario, load_instance, load_scenarios, random_instance
from .model import CEAModel

RESULTS = Path(__file__).resolve().parents[2] / "results"


def _summary_row(sol: dict) -> dict:
    """Flatten a solution into one table row (design decisions + KPIs)."""
    o, k = sol["objectives"], sol["kpi"]
    mods = sol["modules"]
    techs = list(sol["tech"])
    row = {
        "cost_meur": o["cost"] / 1e6, "ghg_kt": o["ghg"] / 1e6, "water_km3": o["water"] / 1e3,
        "open_sites": " ".join(sol["open_sites"]),
        "gh_ha": sum(v for key, v in mods.items() if key.endswith("|GH")) * 1.0,
        "vf_m2": sum(v for key, v in mods.items() if key.endswith("|VF")) * 2000.0,
        "pv_kwp": sum(sol["pv_kwp"].values()),
        "waste_heat_sites": " ".join(t.split("|")[0] for t in techs if t.endswith("|WH")),
        "recirc_sites": " ".join(t.split("|")[0] for t in techs if t.endswith("|RW")),
        "digester_sites": " ".join(t.split("|")[0] for t in techs if t.endswith("|RV")),
    }
    row.update({f"kpi_{a}": b for a, b in k.items()})
    return row


def _jsonable(x):
    if isinstance(x, dict):
        return {str(a): _jsonable(b) for a, b in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x


def external_only(model: CEAModel) -> dict:
    """Reference case: no local CEA at all, all demand bought on the conventional market."""
    for v in model.y.values():
        v.SetUb(0)
    model.clear_limits()
    model.set_objective({"cost": 1.0})
    model.solve()
    sol = model.extract()
    for v in model.y.values():
        v.SetUb(1)
    return sol


def lexicographic(model: CEAModel, order, caps: dict | None = None, rel_tol: float = 1e-7) -> dict | None:
    """Optimise objectives in the given order, each time fixing the previous optimum,
    subject to optional upper limits ('caps') on some objectives. Returns None if infeasible."""
    model.clear_limits()
    for k, ub in (caps or {}).items():
        model.set_upper(k, ub)
    sol = None
    for o in order:
        model.set_objective({o: 1.0})
        if not model.solve():
            model.clear_limits()
            return None
        vals = model.objective_values()
        sol = model.extract()                       # read before the model is modified
        model.set_upper(o, vals[o] + abs(vals[o]) * rel_tol + 1e-6)
    model.clear_limits()
    return sol


def min_cost_with_ghg_cap(model: CEAModel, cap_kg: float) -> dict | None:
    return lexicographic(model, ("cost", "ghg", "water"), caps={"ghg": cap_kg})


def decision_points(model: CEAModel, ref: dict) -> dict:
    """Two points that answer concrete questions relative to today's supply (reference)."""
    r = ref["objectives"]
    return {
        # cheapest local network that is no worse than today on climate AND water
        "no_regret": lexicographic(model, ("cost", "ghg", "water"), caps={"ghg": r["ghg"], "water": r["water"]}),
        # lowest-emission network that costs no more than today's supply
        "climate_best_same_cost": lexicographic(model, ("ghg", "cost", "water"), caps={"cost": r["cost"]}),
    }


def run_pareto(inst=None, grid=None, rel_gap=1e-5, out=RESULTS, log=print) -> dict:
    inst = inst or load_instance()
    out.mkdir(parents=True, exist_ok=True)
    model = CEAModel(inst, rel_gap=rel_gap)
    log(f"model size: {model.size()}")
    ref = external_only(model)
    res = augmecon2(model, primary="cost", constrained=("ghg", "water"),
                    grid=grid or {"ghg": 12, "water": 6}, log=log)
    front = res["front"]
    ci = compromise(front)
    rows = []
    for n, p in enumerate(front):
        r = {"point": n, **_summary_row(p["solution"]), "is_compromise": n == ci}
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "pareto_front_3obj.csv", index=False)
    res["payoff"].to_csv(out / "payoff_table.csv")
    (out / "compromise_solution.json").write_text(json.dumps(_jsonable(front[ci]["solution"]), indent=1))
    (out / "reference_external_only.json").write_text(json.dumps(_jsonable(ref), indent=1))
    # extremes of the front, for the decision plots
    extremes = {
        "min_cost": front[int(df.cost_meur.idxmin())]["solution"],
        "min_ghg": front[int(df.ghg_kt.idxmin())]["solution"],
        "min_water": front[int(df.water_km3.idxmin())]["solution"],
        "compromise": front[ci]["solution"],
    }
    extremes.update(decision_points(model, ref))
    extremes["external_only"] = ref
    (out / "front_extremes.json").write_text(json.dumps(_jsonable(extremes), indent=1))
    pd.DataFrame([{"solution": k, **_summary_row(v)} for k, v in extremes.items() if v]).to_csv(
        out / "key_solutions.csv", index=False)
    meta = {"n_milps": res["n_solves"], "runtime_s": res["runtime_s"], "n_front": len(front),
            "compromise_index": ci, "model_size": model.size(), "ideal": res["ideal"], "nadir": res["nadir"]}
    (out / "pareto_meta.json").write_text(json.dumps(_jsonable(meta), indent=1))
    return {"df": df, "ref": ref, "res": res, "meta": meta}


def run_scenarios(base=None, grid_ghg=16, rel_gap=1e-5, out=RESULTS, log=print) -> pd.DataFrame:
    base = base or load_instance()
    out.mkdir(parents=True, exist_ok=True)
    fronts, summary = [], []
    for name, sc in load_scenarios().items():
        t0 = time.perf_counter()
        inst = apply_scenario(base, sc["overrides"])
        model = CEAModel(inst, rel_gap=rel_gap)
        ref = external_only(model)
        res = augmecon2(model, primary="cost", constrained=("ghg",), grid={"ghg": grid_ghg}, log=log)
        for p in res["front"]:
            fronts.append({"scenario": name, "label": sc["label"], **_summary_row(p["solution"])})
        f = pd.DataFrame([_summary_row(p["solution"]) for p in res["front"]])
        ref_ghg = ref["objectives"]["ghg"]
        lo, hi = f.loc[f.cost_meur.idxmin()], f.loc[f.ghg_kt.idxmin()]
        be = min_cost_with_ghg_cap(model, ref_ghg)
        m20 = min_cost_with_ghg_cap(model, 0.8 * ref_ghg)
        row = {
            "scenario": name, "label": sc["label"],
            "ref_cost_meur": ref["objectives"]["cost"] / 1e6, "ref_ghg_kt": ref_ghg / 1e6,
            "ref_water_km3": ref["objectives"]["water"] / 1e3,
            "mincost_cost_meur": lo.cost_meur, "mincost_ghg_kt": lo.ghg_kt, "mincost_water_km3": lo.water_km3,
            "mincost_local_share": lo.kpi_local_share_total,
            "minghg_cost_meur": hi.cost_meur, "minghg_ghg_kt": hi.ghg_kt,
            "minghg_local_share": hi.kpi_local_share_total,
            "avg_abatement_eur_per_t": (hi.cost_meur - lo.cost_meur) * 1e6 / max((lo.ghg_kt - hi.ghg_kt) * 1e3, 1e-9),
            "breakeven_cost_meur": be["objectives"]["cost"] / 1e6 if be else None,
            "minus20_cost_meur": m20["objectives"]["cost"] / 1e6 if m20 else None,
            "minus20_local_share": m20["kpi"]["local_share_total"] if m20 else None,
            "n_front": len(res["front"]), "runtime_s": time.perf_counter() - t0,
        }
        summary.append(row)
        log(f"scenario {name}: done in {row['runtime_s']:.0f}s")
    pd.DataFrame(fronts).to_csv(out / "scenario_fronts.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(out / "scenario_summary.csv", index=False)
    return s


SCALING_PLAN = (((5, 8), (1, 2, 3)), ((10, 16), (1, 2, 3)), ((20, 32), (1, 2, 3)), ((40, 64), (1,)))


def run_scaling(plan=SCALING_PLAN, time_limit_s=300, rel_gap=1e-4, out=RESULTS, log=print) -> pd.DataFrame:
    """Single-objective (min cost) solves on growing random instances.
    plan: sequence of ((n_sites, n_customers), seeds)."""
    out.mkdir(parents=True, exist_ok=True)
    base = load_instance()
    rows = []
    for (ns, nc), seeds in plan:
        for seed in seeds:
            inst = random_instance(ns, nc, seed=seed, base=base)
            model = CEAModel(inst, time_limit_s=time_limit_s, rel_gap=rel_gap)
            model.set_objective({"cost": 1.0})
            ok = model.solve()
            row = {"sites": ns, "customers": nc, "seed": seed, **model.size(),
                   "build_s": model.build_time_s, "solve_s": model.last_solve_time_s,
                   "status": model.status_name, "gap": model.mip_gap() if ok else None}
            rows.append(row)
            log(f"scaling S={ns} C={nc} seed={seed}: {row['variables']} vars, "
                f"{row['solve_s']:.1f}s, {row['status']}, gap={row['gap']}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "scaling.csv", index=False)
    return df
