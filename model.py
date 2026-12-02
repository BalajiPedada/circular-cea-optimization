"""Mixed-integer linear programme (MILP) for designing and planning a circular CEA network.

Strategic decisions (one year, 12 monthly periods):
  * which candidate sites to open                     y[s]       binary
  * how many greenhouse (GH) / vertical-farm (VF) modules to build   m[s,f]  integer
  * how much area of each module type goes to each crop            A[s,f,c] continuous
  * which circular technologies to install per site                z[s,k]  binary
      PV = rooftop solar, WH = waste-heat link, RW = water recirculation / rain-water,
      RV = residue valorisation (on-site anaerobic digester)
  * installed PV capacity                                          pv[s]   continuous
Operational decisions (per month t):
  * shipments to customers x[s,j,c,t], external (conventional / imported) supply e[j,c,t]
  * electricity from grid / own PV, heat from gas boiler / waste heat / biogas,
    residues digested or disposed, water saved by recirculation.

Three objectives (all minimised): total annual cost (EUR), GHG emissions (kg CO2e) and
blue-water use (m3). The class keeps each objective as an explicit linear expression so
they can be combined, bounded (epsilon-constraint) or evaluated after a solve.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict

from ortools.linear_solver import pywraplp

from .data import Instance

OBJECTIVES = ("cost", "ghg", "water")
INF = math.inf


class Expr:
    """Tiny sparse linear expression: {variable: coefficient} + constant."""

    def __init__(self):
        self.terms: dict = defaultdict(float)
        self.const = 0.0

    def add(self, var, coef: float) -> None:
        if coef != 0.0:
            self.terms[var] += coef

    def add_expr(self, other: "Expr", scale: float = 1.0) -> None:
        for v, c in other.terms.items():
            self.terms[v] += scale * c
        self.const += scale * other.const

    def value(self) -> float:
        return self.const + sum(c * v.solution_value() for v, c in self.terms.items())


class CEAModel:
    def __init__(self, inst: Instance, solver: str = "SCIP", time_limit_s: float = 120.0,
                 rel_gap: float = 1e-4, verbose: bool = False):
        self.inst = inst
        self.solver_name = solver
        self.time_limit_s = time_limit_s
        self.rel_gap = rel_gap
        t0 = time.perf_counter()
        self.s = pywraplp.Solver.CreateSolver(solver)
        if self.s is None:
            raise RuntimeError(f"solver {solver} not available in OR-Tools")
        if not verbose:
            self.s.SuppressOutput()
        self._build()
        self.build_time_s = time.perf_counter() - t0
        self.last_status = None
        self.last_solve_time_s = None

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        I, p, s = self.inst, self.inst.p, self.s
        T = I.months

        # parts of each objective, kept separately for reporting
        self.parts = {
            "cost": {k: Expr() for k in ("site & module capex", "crop operations", "circular tech",
                                         "electricity", "heat", "water", "residues", "transport",
                                         "external supply", "carbon price")},
            "ghg": {k: Expr() for k in ("grid electricity", "gas heat", "waste heat", "PV life-cycle",
                                        "residues", "transport", "external supply")},
            "water": {k: Expr() for k in ("local mains water", "external blue water")},
        }
        P = self.parts

        # ---------- strategic variables
        self.y = {i: s.BoolVar(f"y[{i}]") for i in I.sites}
        self.m, self.A, self.z, self.pv = {}, {}, {}, {}
        self.fac_at = {i: [f for f in I.facilities if self._max_mod(i, f) > 0] for i in I.sites}
        self.crops_at = {i: sorted({c for (f, c) in I.fc_pairs if f in self.fac_at[i]}) for i in I.sites}
        for i in I.sites:
            for f in self.fac_at[i]:
                self.m[i, f] = s.IntVar(0, self._max_mod(i, f), f"m[{i},{f}]")
                for (ff, c) in I.fc_pairs:
                    if ff == f:
                        self.A[i, f, c] = s.NumVar(0, INF, f"A[{i},{f},{c}]")
            techs = ["PV", "RW", "RV"] + (["WH"] if I.site[i]["wh_available"] else [])
            for k in techs:
                self.z[i, k] = s.BoolVar(f"z[{i},{k}]")
            self.pv[i] = s.NumVar(0, I.site[i]["pv_max_kwp"], f"pv[{i}]")

        # ---------- operational variables
        self.x = {(i, j, c, t): s.NumVar(0, INF, f"x[{i},{j},{c},{t}]")
                  for i in I.sites for j in I.customers for c in self.crops_at[i] for t in T}
        self.e = {(j, c, t): s.NumVar(0, INF, f"e[{j},{c},{t}]")
                  for j in I.customers for c in I.crops for t in T}
        self.sur = {(i, c, t): s.NumVar(0, INF, f"sur[{i},{c},{t}]")
                    for i in I.sites for c in self.crops_at[i] for t in T}
        op = ("grid", "pvself", "pvexp", "gas", "bio", "rd", "rdisp", "ws")
        self.v = {n: {(i, t): s.NumVar(0, INF, f"{n}[{i},{t}]") for i in I.sites for t in T} for n in op}
        self.wh = {(i, t): s.NumVar(0, INF, f"wh[{i},{t}]")
                   for i in I.sites if (i, "WH") in self.z for t in T}

        # ---------- linking constraints (design)
        for i in I.sites:
            for f in self.fac_at[i]:
                area = I.facility[f]["module_area_m2"]
                s.Add(sum(self.A[i, f, c] for (ff, c) in I.fc_pairs if ff == f) <= area * self.m[i, f])
                s.Add(self.m[i, f] <= self._max_mod(i, f) * self.y[i])
            for (ii, k), zv in self.z.items():
                if ii == i:
                    s.Add(zv <= self.y[i])
            s.Add(self.pv[i] <= I.site[i]["pv_max_kwp"] * self.z[i, "PV"])

        # ---------- demand: local shipments + external supply = demand
        for j in I.customers:
            for c in I.crops:
                for t in T:
                    s.Add(sum(self.x[i, j, c, t] for i in I.sites if c in self.crops_at[i])
                          + self.e[j, c, t] == I.demand[j, c, t])

        # ---------- site balances per month
        g = self.v
        for i in I.sites:
            si = I.site[i]
            M_res, M_w = self._big_m(i)
            for t in T:
                q = {c: self._production(i, c, t) for c in self.crops_at[i]}   # {crop: Expr}
                # product balance: production = shipments + surplus (surplus becomes residue)
                for c in self.crops_at[i]:
                    s.Add(self._lin(q[c]) == sum(self.x[i, j, c, t] for j in I.customers) + self.sur[i, c, t])

                # electricity: grid + own PV >= crop electricity + heat-pump electricity
                elec = Expr()
                for (f, c) in self._pairs(i):
                    elec.add_expr(self._prod_fc(i, f, c, t), I.fc[f, c]["elec_kwh_per_kg"])
                if (i, t) in self.wh:
                    elec.add(self.wh[i, t], si["wh_elec_kwh_per_kwh"])
                s.Add(g["grid"][i, t] + g["pvself"][i, t] >= self._lin(elec))
                pv_gen = p["pv_yield_kwh_kwp_yr"] * I.profile["pv"][t]
                s.Add(g["pvself"][i, t] + g["pvexp"][i, t] <= pv_gen * self.pv[i])

                # heat: gas boiler + waste heat + biogas >= greenhouse heat demand
                heat = Expr()
                for (f, c) in self._pairs(i):
                    hd = I.fc[f, c]["heat_kwh_m2_yr"] * I.profile["gh_heat"][t]
                    heat.add(self.A[i, f, c], hd)
                supply = g["gas"][i, t] + g["bio"][i, t]
                if (i, t) in self.wh:
                    supply = supply + self.wh[i, t]
                    s.Add(self.wh[i, t] <= si["wh_cap_mwh_month"] * 1000 * self.z[i, "WH"])
                s.Add(supply >= self._lin(heat))

                # residues: crop residues + unsold surplus are digested on site or disposed
                res = Expr()
                for (f, c) in self._pairs(i):
                    res.add_expr(self._prod_fc(i, f, c, t), I.fc[f, c]["residue_kg_per_kg"])
                for c in self.crops_at[i]:
                    res.add(self.sur[i, c, t], 1.0)
                s.Add(g["rd"][i, t] + g["rdisp"][i, t] == self._lin(res))
                s.Add(g["rd"][i, t] <= M_res * self.z[i, "RV"])
                s.Add(g["bio"][i, t] <= p["biogas_heat_kwh_per_kg"] * g["rd"][i, t])

                # water: gross use; recirculation saves a share of it if RW installed
                water = Expr()
                save_cap = Expr()
                for (f, c) in self._pairs(i):
                    w = I.fc[f, c]["water_l_per_kg"] / 1000.0
                    water.add_expr(self._prod_fc(i, f, c, t), w)
                    save_cap.add_expr(self._prod_fc(i, f, c, t), w * I.facility[f]["water_recirc_saving"])
                s.Add(g["ws"][i, t] <= self._lin(save_cap))
                s.Add(g["ws"][i, t] <= M_w * self.z[i, "RW"])

                # ---- objective contributions (monthly)
                P["cost"]["electricity"].add(g["grid"][i, t], p["elec_price_eur_kwh"])
                P["cost"]["electricity"].add(g["pvexp"][i, t], -p["pv_export_price_eur_kwh"])
                P["cost"]["heat"].add(g["gas"][i, t], p["gas_price_eur_kwh"] / p["boiler_efficiency"])
                if (i, t) in self.wh:
                    P["cost"]["heat"].add(self.wh[i, t], si["wh_price_eur_kwh"])
                    P["ghg"]["waste heat"].add(self.wh[i, t], si["wh_ef_kg_kwh"])
                P["cost"]["water"].add_expr(water, p["water_price_eur_m3"])
                P["cost"]["water"].add(g["ws"][i, t], -p["water_price_eur_m3"])
                P["cost"]["residues"].add(g["rdisp"][i, t], p["residue_disposal_cost_eur_kg"])
                P["cost"]["residues"].add(g["rd"][i, t], p["rv_opex_eur_kg"])

                P["ghg"]["grid electricity"].add(g["grid"][i, t], p["ef_grid_kg_kwh"])
                P["ghg"]["gas heat"].add(g["gas"][i, t], p["ef_gas_kg_kwh_fuel"] / p["boiler_efficiency"])
                P["ghg"]["PV life-cycle"].add(g["pvself"][i, t], p["ef_pv_kg_kwh"])
                P["ghg"]["PV life-cycle"].add(g["pvexp"][i, t], p["ef_pv_kg_kwh"])
                P["ghg"]["residues"].add(g["rdisp"][i, t], p["ef_residue_disposal_kg_kg"])
                P["ghg"]["residues"].add(g["rd"][i, t], p["ef_residue_digestion_kg_kg"])

                P["water"]["local mains water"].add_expr(water)
                P["water"]["local mains water"].add(g["ws"][i, t], -1.0)

            # ---- objective contributions (annual, design)
            P["cost"]["site & module capex"].add(self.y[i], si["fixed_cost_eur_yr"])
            for f in self.fac_at[i]:
                fd = I.facility[f]
                P["cost"]["site & module capex"].add(self.m[i, f], fd["capex_eur_m2_yr"] * fd["module_area_m2"])
            for (f, c) in self._pairs(i):
                P["cost"]["crop operations"].add(self.A[i, f, c], I.fc[f, c]["opex_eur_m2_yr"])
            P["cost"]["circular tech"].add(self.z[i, "PV"], p["pv_fixed_eur_yr"])
            P["cost"]["circular tech"].add(self.pv[i], p["pv_capex_eur_kwp_yr"])
            P["cost"]["circular tech"].add(self.z[i, "RW"], si["rw_fixed_eur_yr"])
            P["cost"]["circular tech"].add(self.z[i, "RV"], p["rv_fixed_eur_yr"])
            if (i, "WH") in self.z:
                P["cost"]["circular tech"].add(self.z[i, "WH"], si["wh_fixed_eur_yr"])

        # ---------- transport and external supply
        for (i, j, c, t), xv in self.x.items():
            d = I.dist[i, j]
            P["cost"]["transport"].add(xv, p["transport_cost_eur_kgkm"] * d)
            P["ghg"]["transport"].add(xv, p["ef_transport_kg_kgkm"] * d)
        for (j, c, t), ev in self.e.items():
            ex = I.ext[c, t]
            P["cost"]["external supply"].add(ev, ex["cost"])
            P["ghg"]["external supply"].add(ev, ex["ghg"])
            P["water"]["external blue water"].add(ev, ex["water"] / 1000.0)

        # ---------- totals
        self.obj = {k: Expr() for k in OBJECTIVES}
        for k in ("ghg", "water"):
            for part in P[k].values():
                self.obj[k].add_expr(part)
        if p.get("carbon_price_eur_t", 0.0):
            P["cost"]["carbon price"].add_expr(self.obj["ghg"], p["carbon_price_eur_t"] / 1000.0)
        for part in P["cost"].values():
            self.obj["cost"].add_expr(part)

        # ---------- limit constraints used by lexicographic and epsilon-constraint methods:
        #            f_k(x) + slack_k  in [lb, ub]
        self.slack, self.lim = {}, {}
        for k in OBJECTIVES:
            self.slack[k] = s.NumVar(0, 0, f"slack[{k}]")
            ct = s.Constraint(-s.infinity(), s.infinity(), f"limit[{k}]")
            for v, c in self.obj[k].terms.items():
                ct.SetCoefficient(v, c)
            ct.SetCoefficient(self.slack[k], 1.0)
            self.lim[k] = ct

    # ------------------------------------------------------------------ helpers
    def _max_mod(self, i, f) -> int:
        return int(self.inst.site[i][f"max_{f.lower()}_modules"])

    def _pairs(self, i):
        return [(f, c) for (f, c) in self.inst.fc_pairs if f in self.fac_at[i]]

    def _prod_fc(self, i, f, c, t) -> Expr:
        I = self.inst
        d = I.fc[f, c]
        e = Expr()
        e.add(self.A[i, f, c], d["yield_kg_m2_yr"] * I.profile[d["yield_profile"]][t])
        return e

    def _production(self, i, c, t) -> Expr:
        e = Expr()
        for f in self.fac_at[i]:
            if (f, c) in self.inst.fc:
                e.add_expr(self._prod_fc(i, f, c, t))
        return e

    def _lin(self, e: Expr):
        return self.s.Sum([c * v for v, c in e.terms.items()]) + e.const

    def _big_m(self, i):
        """Upper bounds on monthly residue (kg) and water saving (m3) at site i."""
        I = self.inst
        m_res = m_w = 0.0
        for f in self.fac_at[i]:
            area = I.facility[f]["module_area_m2"] * self._max_mod(i, f)
            best_r = best_w = 0.0
            for (ff, c) in I.fc_pairs:
                if ff != f:
                    continue
                d = I.fc[f, c]
                peak = d["yield_kg_m2_yr"] * max(I.profile[d["yield_profile"]].values())
                best_r = max(best_r, peak * (d["residue_kg_per_kg"] + 1.0))
                best_w = max(best_w, peak * d["water_l_per_kg"] / 1000 * I.facility[f]["water_recirc_saving"])
            m_res += best_r * area
            m_w += best_w * area
        return m_res * 1.01 + 1.0, m_w * 1.01 + 1.0

    # ------------------------------------------------------------------ solving
    def clear_limits(self) -> None:
        for k in OBJECTIVES:
            self.lim[k].SetBounds(-self.s.infinity(), self.s.infinity())
            self.slack[k].SetUb(0.0)

    def set_upper(self, k: str, ub: float) -> None:
        """f_k(x) <= ub (no slack)."""
        self.lim[k].SetBounds(-self.s.infinity(), ub - self.obj[k].const)
        self.slack[k].SetUb(0.0)

    def set_epsilon(self, k: str, eps: float) -> None:
        """f_k(x) + s_k = eps, s_k >= 0  (AUGMECON form)."""
        self.lim[k].SetBounds(eps - self.obj[k].const, eps - self.obj[k].const)
        self.slack[k].SetUb(self.s.infinity())

    def set_objective(self, weights: dict[str, float], slack_weights: dict[str, float] | None = None) -> None:
        o = self.s.Objective()
        o.Clear()
        const = 0.0
        coefs: dict = defaultdict(float)
        for k, w in weights.items():
            for v, c in self.obj[k].terms.items():
                coefs[v] += w * c
            const += w * self.obj[k].const
        for k, w in (slack_weights or {}).items():
            coefs[self.slack[k]] += w
        for v, c in coefs.items():
            o.SetCoefficient(v, c)
        o.SetOffset(const)
        o.SetMinimization()

    def solve(self) -> bool:
        self.s.SetTimeLimit(int(self.time_limit_s * 1000))
        params = pywraplp.MPSolverParameters()
        params.SetDoubleParam(params.RELATIVE_MIP_GAP, self.rel_gap)
        t0 = time.perf_counter()
        status = self.s.Solve(params)
        self.last_solve_time_s = time.perf_counter() - t0
        self.last_status = status
        return status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE)

    @property
    def status_name(self) -> str:
        names = {pywraplp.Solver.OPTIMAL: "optimal", pywraplp.Solver.FEASIBLE: "feasible",
                 pywraplp.Solver.INFEASIBLE: "infeasible", pywraplp.Solver.UNBOUNDED: "unbounded",
                 pywraplp.Solver.ABNORMAL: "abnormal", pywraplp.Solver.NOT_SOLVED: "not_solved"}
        return names.get(self.last_status, str(self.last_status))

    def mip_gap(self) -> float:
        o = self.s.Objective()
        val, bound = o.Value(), o.BestBound()
        return abs(val - bound) / max(abs(val), 1e-9)

    def objective_values(self) -> dict[str, float]:
        return {k: self.obj[k].value() for k in OBJECTIVES}

    def size(self) -> dict:
        n_int = sum(1 for v in self.s.variables() if v.integer())
        return {"variables": self.s.NumVariables(), "integer_variables": n_int,
                "constraints": self.s.NumConstraints()}

    # ------------------------------------------------------------------ results
    def extract(self, tol: float = 1e-6) -> dict:
        """Decision summary of the last solution (annual figures unless stated)."""
        I = self.inst
        val = lambda v: v.solution_value()
        sol = {"objectives": self.objective_values()}
        sol["cost_breakdown"] = {k: e.value() for k, e in self.parts["cost"].items()}
        sol["ghg_breakdown"] = {k: e.value() for k, e in self.parts["ghg"].items()}
        sol["water_breakdown"] = {k: e.value() for k, e in self.parts["water"].items()}
        sol["open_sites"] = [i for i in I.sites if val(self.y[i]) > 0.5]
        sol["modules"] = {f"{i}|{f}": int(round(val(m))) for (i, f), m in self.m.items() if val(m) > 0.5}
        sol["area_m2"] = {f"{i}|{f}|{c}": val(a) for (i, f, c), a in self.A.items() if val(a) > 1.0}
        sol["tech"] = {f"{i}|{k}": 1 for (i, k), zv in self.z.items() if val(zv) > 0.5}
        sol["pv_kwp"] = {i: val(v) for i, v in self.pv.items() if val(v) > 1.0}

        prod = defaultdict(float)          # (site, facility, crop) -> kg/yr
        prod_month = defaultdict(float)    # (crop, month, facility) -> kg
        for (i, f, c), a in self.A.items():
            av = val(a)
            if av <= tol:
                continue
            for t in I.months:
                q = I.fc[f, c]["yield_kg_m2_yr"] * I.profile[I.fc[f, c]["yield_profile"]][t] * av
                prod[i, f, c] += q
        ship = defaultdict(float)
        local_month = defaultdict(float)
        for (i, j, c, t), xv in self.x.items():
            q = val(xv)
            if q > tol:
                ship[i, j] += q
                local_month[c, t] += q
        # split monthly local supply by facility type in proportion to production at each site
        for (i, j, c, t), xv in self.x.items():
            q = val(xv)
            if q <= tol:
                continue
            tot = sum(I.fc[f, c]["yield_kg_m2_yr"] * I.profile[I.fc[f, c]["yield_profile"]][t]
                      * val(self.A[i, f, c]) for f in self.fac_at[i] if (i, f, c) in self.A)
            for f in self.fac_at[i]:
                if (i, f, c) in self.A and tot > 0:
                    share = (I.fc[f, c]["yield_kg_m2_yr"] * I.profile[I.fc[f, c]["yield_profile"]][t]
                             * val(self.A[i, f, c])) / tot
                    prod_month[c, t, f] += q * share
        ext_month = defaultdict(float)
        for (j, c, t), ev in self.e.items():
            ext_month[c, t] += val(ev)

        sol["production_kg"] = {f"{i}|{f}|{c}": v for (i, f, c), v in prod.items()}
        sol["shipments_kg"] = {f"{i}|{j}": v for (i, j), v in ship.items()}
        sol["monthly_local_by_facility_kg"] = {f"{c}|{t}|{f}": v for (c, t, f), v in prod_month.items()}
        sol["monthly_external_kg"] = {f"{c}|{t}": v for (c, t), v in ext_month.items()}

        tot = lambda n: sum(val(v) for v in self.v[n].values())
        surplus = sum(val(v) for v in self.sur.values())
        demand = {c: sum(I.demand[j, c, t] for j in I.customers for t in I.months) for c in I.crops}
        external = {c: sum(ext_month[c, t] for t in I.months) for c in I.crops}
        heat_total = tot("gas") + tot("bio") + sum(val(v) for v in self.wh.values())
        elec_total = tot("grid") + tot("pvself")
        residues = tot("rd") + tot("rdisp")
        gross_water = sol["water_breakdown"]["local mains water"] + tot("ws")
        sol["flows"] = {
            "grid_kwh": tot("grid"), "pv_self_kwh": tot("pvself"), "pv_export_kwh": tot("pvexp"),
            "gas_heat_kwh": tot("gas"), "biogas_heat_kwh": tot("bio"),
            "waste_heat_kwh": sum(val(v) for v in self.wh.values()),
            "residue_digested_kg": tot("rd"), "residue_disposed_kg": tot("rdisp"),
            "unsold_surplus_kg": surplus, "water_saved_m3": tot("ws"), "local_gross_water_m3": gross_water,
        }
        sol["kpi"] = {
            "local_share_" + c: 1 - external[c] / demand[c] for c in I.crops
        }
        sol["kpi"].update({
            "local_share_total": 1 - sum(external.values()) / sum(demand.values()),
            "renewable_or_recovered_electricity_share": (tot("pvself") / elec_total) if elec_total > 0 else 0.0,
            "recovered_heat_share": ((heat_total - tot("gas")) / heat_total) if heat_total > 0 else 0.0,
            "residue_valorisation_rate": (tot("rd") / residues) if residues > 0 else 0.0,
            "water_recirculation_share": (tot("ws") / gross_water) if gross_water > 0 else 0.0,
        })
        return sol
