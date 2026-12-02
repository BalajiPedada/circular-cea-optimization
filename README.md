# Multi-objective optimisation of a circular controlled-environment agriculture (CEA) network

A runnable Python demonstration of the kind of model asked for in the WUR PhD vacancy
**"Optimization of circular Controlled Environment Agricultural Systems"** (Operations Research and Logistics,
with Agricultural Biosystems Engineering).

The question: a region buys tomatoes, lettuce and herbs from conventional growers and importers. Should it build
local greenhouses and vertical farms? If so, where, how large, growing which crops, and with which circular
technologies (waste heat, solar PV, residue digestion, water recirculation)? And what does each design cost in money,
greenhouse-gas emissions and blue water?

The model answers this as a **three-objective mixed-integer linear programme (MILP)** that links strategic network
design to monthly operations, solved with the **AUGMECON2** augmented ε-constraint method to obtain the Pareto front.

> **All data are synthetic.** The numbers are illustrative values in plausible ranges for the Netherlands. They
> are not calibrated to any company or study, so the results show how the method works, not what a real
> region should do. Every input is a plain CSV/JSON file in `data/`, so real data can replace it directly.

Author: Balaji Pedada · Master's in Advanced Industrial Engineering (TH Rosenheim)

### How it maps to the vacancy

| Task in the vacancy | Where it is in this project |
|---|---|
| Multi-objective optimisation models for CEA systems and supply chains | 3-objective MILP: site selection, greenhouse / vertical-farm sizing, crop allocation, circular technologies and monthly distribution to customers (`model.py`) |
| Circular agri-food systems from a systems perspective | Energy, heat, water and residue flows are linked at each site: waste heat, PV, biogas from residues, water recirculation (Water-Energy-Food nexus) |
| Algorithms for large-scale optimisation | AUGMECON2 with bypass rule (`augmecon.py`); scaling test on instances up to about 94,000 variables |
| Sustainability trade-offs with real-world data and scenario analysis | Pareto front, decision points relative to today's supply, four scenarios; all inputs in plain CSV/JSON ready for real data |
| Python and data handling | Python, OR-Tools (SCIP), pandas, matplotlib, pytest; every figure has a CSV twin in `results/` |

---

## Headline results (baseline case)

![Pareto front](results/figures/fig1_pareto_front.png)

Reference point "today": all demand bought externally — **€20.5 M/yr, 7.59 kt CO₂e/yr, 429 thousand m³ blue water/yr.**

| Design (one point on the front) | Cost | GHG | Blue water | Local share of demand |
|---|---|---|---|---|
| Lowest cost | €17.2 M (−16%) | 9.99 kt (**+32%**) | 335 k m³ (−22%) | 53% |
| No-regret: CO₂ and water no worse than today | €18.0 M (−12%) | 7.59 kt (±0%) | 405 k m³ (−6%) | 23% |
| Lowest CO₂ at today's cost | €20.5 M (±0%) | 6.00 kt (−21%) | 401 k m³ (−7%) | 15% |
| Lowest CO₂ | €22.3 M (+9%) | 5.95 kt (−22%) | 401 k m³ (−7%) | 15% |
| Lowest water use | €33.3 M (+62%) | 15.84 kt (+109%) | 208 k m³ (−52%) | 87% |

What the front shows:

1. **Cheapest is not greenest.** The lowest-cost network grows 53% of demand locally, but its greenhouses are
   heated with gas, so emissions rise by about a third compared with buying everything externally.
2. **Circularity is what makes local production low-carbon.** The low-CO₂ designs cover about 97% of greenhouse
   heat with recovered heat (industrial / data-centre waste heat and biogas from crop residues) and digest
   88–100% of residues. Without waste heat (scenario below), the best achievable cut shrinks from −22% to −16%.
3. **Grow locally only where it beats the alternative.** In every low-CO₂ design, lettuce stays external
   (field lettuce is already low-carbon), tomatoes are grown locally only in recovered-heat greenhouses, and the
   vertical farms grow herbs, replacing air-freighted winter herbs (the most carbon-intensive supply in the data).
4. **Water and climate pull in opposite directions.** Minimising water drives production into vertical farms and
   recirculation, which more than doubles emissions compared with today (grid electricity and gas). A
   decision-maker needs the whole front, not one optimum.
5. **The ends of the front are not sensible designs.** Going from "lowest CO₂ at today's cost" (6.00 kt) to the
   absolute minimum (5.95 kt) costs another €1.8 M/yr, about €42,000 per tonne. The extreme point even builds
   a 1 ha greenhouse at S4 and uses 2 m² of it, because that saves a few more kilograms of CO₂. That is
   mathematically correct for a lexicographic optimum, and a good reason to choose designs near the knee of the front.

![Key solutions](results/figures/fig2_key_solutions.png)
![Cost and GHG breakdown](results/figures/fig3_cost_ghg_breakdown.png)

### Scenario analysis

Cost–emission fronts (water unconstrained) under four scenarios:

![Scenarios](results/figures/fig4_scenarios.png)

| Scenario | Lowest GHG reachable | Cost of matching today's CO₂ | Cost of −20% CO₂ |
|---|---|---|---|
| Baseline (grid 0.20 kg/kWh) | 5.95 kt (−22%) | €17.96 M (−12%) | €19.79 M (−4%) |
| Decarbonised grid (0.05 kg/kWh) | 5.70 kt (−25%) | €17.87 M (−13%) | €19.11 M (−7%) |
| Energy price shock (power €0.30, gas €0.08/kWh) | 5.95 kt (−22%) | €18.36 M (−11%) | €19.92 M (−3%) |
| No waste heat available | 6.41 kt (−16%) | €18.55 M (−10%) | not reachable |

(Percentages relative to today's €20.5 M and 7.59 kt; external-supply prices are held constant.)

The price shock cuts the lowest-cost local share from 53% to 29% (gas-heated greenhouses lose their advantage),
but leaves the low-carbon end of the front almost unchanged, because those designs already run on recovered heat.

### What the "lowest CO₂ at today's cost" network looks like

![Network map](results/figures/fig5_network_map.png)
![Monthly supply](results/figures/fig6_monthly_supply.png)

---

## Model

**Sets:** candidate sites *s* (5), customers *j* (8), crops *c* (tomato, lettuce, herbs), facility types *f*
(glass greenhouse, LED vertical farm), months *t* (12), circular technologies *k* (PV, waste heat, water
recirculation, residue digester).

**Strategic decisions (one representative year)**
- open site *s* — binary *y_s*
- number of modules of type *f* at *s* — integer *m_sf*
- area for crop *c* in those modules — continuous *A_sfc*
- install circular technology *k* at *s* — binary *z_sk*; installed PV capacity *pv_s*

**Operational decisions (per month)**
- shipments site → customer *x_sjct*, external supply *e_jct*, unsold surplus
- grid electricity, PV self-use and export, gas heat, waste heat, biogas heat
- residues digested or disposed, water saved by recirculation

**Main constraints**
- demand: Σ_s x_sjct + e_jct = d_jct for every customer, crop and month
- product balance: monthly production (area × yield × seasonal profile) = shipments + surplus; surplus becomes residue
- electricity: grid + PV self-use ≥ crop electricity (+ heat-pump electricity for low-grade waste heat); PV ≤ capacity × monthly profile
- heat: gas + waste heat + biogas ≥ greenhouse heat demand; waste heat ≤ site capacity · z; biogas ≤ factor × residues digested
- residues: digested + disposed = crop residues + surplus; digestion only with a digester
- water: savings ≤ recirculation share × gross water use, only with recirculation installed
- linking: modules and technologies only at open sites; area ≤ module area × modules

**Objectives (all minimised)**
- *f₁* cost (€/yr): annualised site, module and technology capex, crop operations, energy, water, residue handling,
  transport, external purchases (optional carbon price)
- *f₂* GHG (kg CO₂e/yr): grid electricity, gas, waste heat, PV life-cycle, residues, transport, embodied emissions of external supply
- *f₃* blue water (m³/yr): local mains water after recirculation + blue-water footprint of external supply

**Size of the case study:** 2,365 variables (31 integer), 1,003 constraints.

### Solution method

`src/cea_opt/augmecon.py` implements **AUGMECON2** (Mavrotas & Florios, 2013):

1. Lexicographic payoff table → ideal and nadir points of each objective.
2. Grid over the ranges of *f₂* and *f₃*; at each grid point solve
   min *f₁* − δ·r₁·(s₂/r₂ + 10⁻¹·s₃/r₃) subject to *f₂* + s₂ = ε₂, *f₃* + s₃ = ε₃, s ≥ 0.
   The slack terms rule out weakly efficient solutions; scaling by *r₁* keeps them above the solver tolerance.
3. The bypass rule skips grid points whose solution would repeat, and a tighter ε is skipped once one is infeasible.
4. Duplicates and dominated points are removed; a "balanced" point closest to the ideal (range-normalised) is reported.

Baseline run: 34 ε-constraint MILPs (plus 9 for the payoff table), 25 efficient points, about 3 minutes
(SCIP through OR-Tools, 2-core cloud machine).

### Scaling

Single-objective (minimum-cost) solves on larger random instances built from the same site archetypes:

![Scaling](results/figures/fig7_scaling.png)

(Dashed line: the largest instance stopped at the 300 s time limit, so its true solve time is longer.)

| Sites × customers | Variables (integer) | Constraints | Solve time (median of seeds) | Result |
|---|---|---|---|---|
| 5 × 8 (case study size) | 2,365 (31) | 1,003 | 1.1 s | optimal, 3 of 3 seeds |
| 10 × 16 | 7,415 (62) | 2,003 | 11 s | optimal, 3 of 3 seeds |
| 20 × 32 | 25,579 (124) | 4,003 | 154 s | optimal within 0.01% gap, 3 of 3 seeds |
| 40 × 64 | 94,163 (248) | 8,003 | 300 s (time limit) | feasible, 0.44% gap, 1 seed |

Solve time grows much faster than model size. At this rate, a three-objective front at 20 × 32 (about 40 MILPs)
would take well over an hour.

Larger instances (and full Pareto fronts on them) are where decomposition methods (e.g. Benders decomposition
between design and monthly operations) or commercial solvers would come in — see *Next steps*.

---

## Repository layout

```
data/                 inputs: sites, customers, facilities, crop data, monthly profiles,
                      external supply, scalar parameters, scenarios
src/cea_opt/
  data.py             loads the data into one Instance; scenario overrides; random instances
  model.py            the MILP (OR-Tools), objective parts kept separately for reporting
  augmecon.py         payoff table, AUGMECON2, non-dominated filter, compromise point
  experiments.py      Pareto front, decision points, scenarios, scaling test -> results/
  plots.py            figures 1-7 from the CSV/JSON in results/
tests/test_model.py   sanity tests (demand met, balances, objective parts, reference case, front non-dominated)
results/              all outputs as CSV/JSON; figures in results/figures/
run_all.py            runs everything and redraws the figures
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q          # 9 sanity tests, under a minute
python run_all.py --quick    # coarser grids and a smaller scaling test, about 6 minutes
python run_all.py            # full experiments, about 20 minutes
python run_all.py --figures  # only redraw the figures from results/
```

No commercial solver is needed: OR-Tools ships with SCIP.

## Data and assumptions

- One representative year in 12 monthly periods; regional demand of 9,000 t tomato, 3,000 t lettuce and
  400 t herbs per year, split over 8 customers (city hubs, retail distribution centres, suburbs, a port town).
- 5 candidate sites with different circular options: a port industrial park and a data-centre campus with
  waste heat, a city-centre warehouse (vertical farm only), a greenhouse cluster, a logistics park with large roofs for PV.
- Greenhouses: 1 ha modules, seasonal yield and heat profiles, no artificial light. Vertical farms: 2,000 m²
  modules, flat yield, high electricity use, no heating.
- External supply differs by season: Dutch/Belgian greenhouses and regional field crops in summer; trucked
  produce from Spain/Morocco and air-freighted herbs in winter, each with its own cost, emission and
  blue-water factor.
- Costs are annualised; prices and emission factors are in `data/parameters.json` and can be changed per scenario
  in `data/scenarios.json`.

## Limitations and next steps

These are the directions a PhD would take the model further:

- **Real data** from greenhouse and vertical-farm partners instead of synthetic inputs, and LCA-based emission
  and water factors.
- **Uncertainty**: prices, yields and demand are fixed here; two-stage stochastic or robust optimisation would
  give designs that hold up across scenarios rather than one optimum per scenario.
- **Time detail**: hourly or daily energy balances (storage, heat buffers, dynamic tariffs) instead of monthly ones.
- **Large-scale algorithms**: Benders or Lagrangian decomposition for national-scale networks, and faster
  exact or heuristic methods for many-objective fronts.
- **More circular loops**: CO₂ supply to greenhouses, nutrient recovery from digestate, insect or fish production
  on residues.
- **More objectives**: land use, nutrient balance, food-security or resilience indicators.

## Reference

Mavrotas, G., & Florios, K. (2013). An improved version of the augmented ε-constraint method (AUGMECON2) for
finding the exact Pareto set in multi-objective integer programming problems. *Applied Mathematics and
Computation*, 219(18), 9652–9669.

## License

MIT — see `LICENSE`.
