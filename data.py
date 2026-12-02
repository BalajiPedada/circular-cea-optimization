"""Load the case-study data (CSV/JSON in ./data) into one Instance object,
and generate larger random instances for the scaling test.

All data are synthetic. Units:
    mass kg, area m2, energy kWh (electric) or kWh_th (heat), water m3 (L in inputs),
    money EUR, emissions kg CO2e, distance km, time = 12 monthly periods.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MONTHS = list(range(1, 13))
TECHS = ["PV", "WH", "RW", "RV"]  # solar PV, waste-heat link, water recirculation, residue digester


@dataclass
class Instance:
    sites: list[str]
    customers: list[str]
    crops: list[str]
    facilities: list[str]
    months: list[int]
    fc_pairs: list[tuple[str, str]]          # feasible (facility, crop) pairs
    site: dict[str, dict]                    # site attributes
    customer: dict[str, dict]
    facility: dict[str, dict]
    fc: dict[tuple[str, str], dict]          # facility-crop technical data
    profile: dict[str, dict[int, float]]     # monthly shares (normalised)
    demand: dict[tuple[str, str, int], float]            # (customer, crop, month) -> kg
    ext: dict[tuple[str, int], dict]                     # (crop, month) -> cost/ghg/water of external supply
    dist: dict[tuple[str, str], float]                   # (site, customer) -> road km
    p: dict                                              # scalar parameters
    name: str = "case_study"
    meta: dict = field(default_factory=dict)

    def copy(self) -> "Instance":
        return copy.deepcopy(self)


def _season_months(spec: str) -> list[int]:
    a, b = (int(v) for v in spec.split("-"))
    return list(range(a, b + 1)) if a <= b else list(range(a, 13)) + list(range(1, b + 1))


def load_instance(data_dir: Path | str = DATA_DIR) -> Instance:
    d = Path(data_dir)
    sites = pd.read_csv(d / "sites.csv")
    cust = pd.read_csv(d / "customers.csv")
    fac = pd.read_csv(d / "facilities.csv")
    fcd = pd.read_csv(d / "facility_crop.csv")
    prof = pd.read_csv(d / "monthly_profiles.csv")
    ext = pd.read_csv(d / "external_supply.csv")
    p = json.loads((d / "parameters.json").read_text())

    site = {r.site: r._asdict() for r in sites.itertuples(index=False)}
    customer = {r.customer: r._asdict() for r in cust.itertuples(index=False)}
    facility = {r.facility: r._asdict() for r in fac.itertuples(index=False)}
    fc = {(r.facility, r.crop): r._asdict() for r in fcd.itertuples(index=False)}
    crops = list(dict.fromkeys(fcd.crop))

    # monthly profiles, each normalised to sum to 1 over the year
    profile = {}
    for col in prof.columns:
        if col == "month":
            continue
        v = prof[col].to_numpy(dtype=float)
        profile[col] = {int(m): float(x) for m, x in zip(prof.month, v / v.sum())}

    shares = cust.set_index("customer").demand_share
    shares = shares / shares.sum()
    demand = {}
    for j in cust.customer:
        for c in crops:
            for t in MONTHS:
                demand[(j, c, t)] = p["annual_demand_kg"][c] * shares[j] * profile[f"demand_{c}"][t]

    ext_d = {}
    for r in ext.itertuples(index=False):
        for t in _season_months(r.months):
            ext_d[(r.crop, t)] = dict(origin=r.origin, cost=r.cost_eur_kg, ghg=r.ghg_kg_per_kg,
                                     water=r.blue_water_l_per_kg)

    dist = {}
    for s, a in site.items():
        for j, b in customer.items():
            dist[(s, j)] = p["road_factor"] * math.hypot(a["x_km"] - b["x_km"], a["y_km"] - b["y_km"])

    inst = Instance(
        sites=list(site), customers=list(customer), crops=crops, facilities=list(facility),
        months=MONTHS, fc_pairs=list(fc), site=site, customer=customer, facility=facility, fc=fc,
        profile=profile, demand=demand, ext=ext_d, dist=dist, p=p,
    )
    _validate(inst)
    return inst


def _validate(inst: Instance) -> None:
    for (c, t) in [(c, t) for c in inst.crops for t in inst.months]:
        assert (c, t) in inst.ext, f"missing external supply for {c}, month {t}"
    for (f, c) in inst.fc_pairs:
        assert f in inst.facility, f"unknown facility {f}"
        assert inst.fc[(f, c)]["yield_profile"] in inst.profile, f"unknown yield profile for {(f, c)}"


def apply_scenario(inst: Instance, overrides: dict) -> Instance:
    """Return a copy of the instance with scalar parameters overridden (scenario analysis)."""
    new = inst.copy()
    for k, v in overrides.items():
        if k == "_disable_waste_heat":
            if v:
                for s in new.sites:
                    new.site[s]["wh_available"] = 0
            continue
        if k not in new.p:
            raise KeyError(f"unknown parameter in scenario: {k}")
        new.p[k] = v
    new.name = inst.name + "+" + ",".join(f"{k}={v}" for k, v in overrides.items())
    return new


def load_scenarios(data_dir: Path | str = DATA_DIR) -> dict:
    return json.loads((Path(data_dir) / "scenarios.json").read_text())


def random_instance(n_sites: int, n_customers: int, seed: int = 0, base: Instance | None = None) -> Instance:
    """Larger synthetic instance for the scaling test: sites are random copies of the
    five case-study site archetypes; customers are spread over a larger region and total
    demand grows with the number of customers."""
    rng = np.random.default_rng(seed)
    base = base or load_instance()
    inst = base.copy()
    scale = n_customers / len(base.customers)
    side = 60.0 * math.sqrt(scale)

    archetypes = list(base.site.values())
    site = {}
    for i in range(n_sites):
        a = dict(archetypes[i % len(archetypes)])
        a["site"] = f"S{i + 1}"
        a["x_km"], a["y_km"] = rng.uniform(0, side, 2)
        a["fixed_cost_eur_yr"] = a["fixed_cost_eur_yr"] * rng.uniform(0.8, 1.2)
        site[a["site"]] = a

    w = rng.uniform(0.5, 1.5, n_customers)
    w = w / w.sum()
    customer = {f"C{j + 1}": dict(customer=f"C{j + 1}", name=f"Customer {j + 1}",
                                  x_km=rng.uniform(0, side), y_km=rng.uniform(0, side),
                                  demand_share=w[j]) for j in range(n_customers)}

    demand = {}
    for j, cd in customer.items():
        for c in inst.crops:
            for t in inst.months:
                demand[(j, c, t)] = (inst.p["annual_demand_kg"][c] * scale * cd["demand_share"]
                                     * inst.profile[f"demand_{c}"][t])
    dist = {(s, j): inst.p["road_factor"] * math.hypot(a["x_km"] - b["x_km"], a["y_km"] - b["y_km"])
            for s, a in site.items() for j, b in customer.items()}

    inst.sites, inst.site = list(site), site
    inst.customers, inst.customer = list(customer), customer
    inst.demand, inst.dist = demand, dist
    inst.name = f"random_S{n_sites}_C{n_customers}_seed{seed}"
    return inst
