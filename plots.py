"""Figures for the README, drawn from the CSV/JSON files in ./results.
Every figure has a CSV twin in ./results with the plotted numbers."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES, FIG, DATA = ROOT / "results", ROOT / "results" / "figures", ROOT / "data"

# palette (validated categorical order; sequential blue ramp; chrome inks)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
EXT = "#bdbdbd"                      # neutral for "external / conventional supply"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)

KEY_ORDER = ["external_only", "min_cost", "no_regret", "climate_best_same_cost", "min_ghg", "min_water"]
KEY_LABEL = {
    "external_only": "Today: all external supply",
    "min_cost": "Lowest cost",
    "no_regret": "No-regret (CO₂ and water ≤ today)",
    "climate_best_same_cost": "Lowest CO₂ at today's cost",
    "min_ghg": "Lowest CO₂",
    "min_water": "Lowest water use",
    "compromise": "Balanced (closest to ideal)",
}
SCEN_COLORS = {"baseline": BLUE, "decarbonised_grid": ORANGE, "energy_price_shock": AQUA, "no_waste_heat": YELLOW}


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.fontsize": 9, "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
        "text.color": INK,
    })


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)


def _load():
    front = pd.read_csv(RES / "pareto_front_3obj.csv")
    keys = json.loads((RES / "front_extremes.json").read_text())
    return front, keys


def _obj(sol):
    o = sol["objectives"]
    return o["cost"] / 1e6, o["ghg"] / 1e6, o["water"] / 1e3


# ---------------------------------------------------------------- 1. Pareto front
def fig_pareto(front, keys):
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    rc, rg, rw = _obj(keys["external_only"])
    xmin = min(front.cost_meur.min(), rc) - 0.6
    ymin = min(front.ghg_kt.min(), rg) - 0.5
    ax.add_patch(plt.Rectangle((xmin, ymin), rc - xmin, rg - ymin, color="#f1f6fd", zorder=0, lw=0))
    wmin, wmax = front.water_km3.min(), max(front.water_km3.max(), rw)
    sc = ax.scatter(front.cost_meur, front.ghg_kt, c=front.water_km3, cmap=SEQ_CMAP, vmin=wmin, vmax=wmax,
                    s=58, edgecolors="white", linewidths=1.2, zorder=3)
    ax.scatter([rc], [rg], marker="s", s=90, color=INK2, edgecolors="white", linewidths=1.2, zorder=4)
    offsets = {"external_only": (12, 8), "min_cost": (14, -20), "no_regret": (-30, 30),
               "climate_best_same_cost": (6, 20), "min_ghg": (14, -5), "min_water": (-150, 10)}
    for k in KEY_ORDER:
        if k not in keys or not keys[k]:
            continue
        c, g, w = _obj(keys[k])
        if k != "external_only":
            ax.scatter([c], [g], c=[w], cmap=SEQ_CMAP, vmin=wmin, vmax=wmax, s=150, edgecolors=INK,
                       linewidths=1.4, zorder=5)
        ax.annotate(KEY_LABEL[k], (c, g), xytext=offsets[k], textcoords="offset points", fontsize=8.5,
                    color=INK, arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8), zorder=6)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.85)
    cb.set_label("Blue-water use (thousand m³/yr)", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, size=0)
    ax.set_xlim(xmin, front.cost_meur.max() + 1.0)
    ax.set_ylim(ymin, front.ghg_kt.max() + 0.8)
    ax.set_xlabel("Total annual cost (million EUR/yr)")
    ax.set_ylabel("GHG emissions (kt CO₂e/yr)")
    ax.set_title("Pareto front: cost vs. emissions vs. water (AUGMECON2, baseline)")
    fig.text(0.0, -0.02, "Each dot is one efficient network design; ringed dots are the key solutions. "
             "Grey square = today's supply (no local CEA);\nshaded area = cheaper and lower-CO₂ than today.", color=INK2, fontsize=8.5)
    _save(fig, "fig1_pareto_front.png")


# ---------------------------------------------------------------- 2. supply mix + circularity
def _supply_shares(sol, inst_demand):
    gh = sum(v for k, v in sol["monthly_local_by_facility_kg"].items() if k.endswith("|GH"))
    vf = sum(v for k, v in sol["monthly_local_by_facility_kg"].items() if k.endswith("|VF"))
    ext = sum(sol["monthly_external_kg"].values())
    tot = gh + vf + ext
    return gh / tot, vf / tot, ext / tot


def fig_key_solutions(keys):
    names = [k for k in KEY_ORDER if keys.get(k)]
    rows = []
    for k in names:
        s = keys[k]
        gh, vf, ex = _supply_shares(s, None)
        kp = s["kpi"]
        rows.append({"solution": KEY_LABEL[k], "greenhouse": gh, "vertical_farm": vf, "external": ex,
                     "pv_share_of_electricity": kp["renewable_or_recovered_electricity_share"],
                     "recovered_heat_share": kp["recovered_heat_share"],
                     "residues_valorised": kp["residue_valorisation_rate"],
                     "water_recirculated": kp["water_recirculation_share"]})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "fig2_key_solutions_table.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(df))[::-1]
    left = np.zeros(len(df))
    for col, color, lab in [("greenhouse", BLUE, "Greenhouse (local)"), ("vertical_farm", ORANGE, "Vertical farm (local)"),
                            ("external", EXT, "External supply")]:
        w = df[col].to_numpy()
        a1.barh(y, w, left=left, color=color, height=0.62, edgecolor="white", linewidth=2, label=lab)
        for yi, li, wi in zip(y, left, w):
            if wi >= 0.09:
                a1.text(li + wi / 2, yi, f"{wi:.0%}", ha="center", va="center", fontsize=8.5,
                        color="white" if color == BLUE else INK)
        left += w
    a1.set_yticks(y, df.solution)
    a1.set_xlim(0, 1)
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a1.grid(axis="y", visible=False)
    a1.set_title("Where the food comes from (share of demand, kg)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=3)

    cols = ["pv_share_of_electricity", "recovered_heat_share", "residues_valorised", "water_recirculated"]
    heads = ["Electricity\nfrom own PV", "Heat from waste\nheat / biogas", "Residues\nvalorised", "Water\nrecirculated"]
    mat = df[cols].to_numpy()
    a2.imshow(mat, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            local = df.loc[i, "external"] < 0.999
            txt = f"{mat[i, j]:.0%}" if local else "–"
            a2.text(j, i, txt, ha="center", va="center", fontsize=9, color="white" if mat[i, j] > 0.55 else INK)
    a2.set_xticks(range(len(cols)), heads, fontsize=8.5)
    a2.set_yticks([])
    a2.grid(False)
    for sp in a2.spines.values():
        sp.set_visible(False)
    a2.set_title("Circularity of the local network")
    fig.tight_layout()
    _save(fig, "fig2_key_solutions.png")


# ---------------------------------------------------------------- 3. cost and GHG breakdown
def fig_breakdown(keys):
    names = [k for k in KEY_ORDER if keys.get(k)]
    cgroups = [("Facilities & crop operations", ["site & module capex", "crop operations"], BLUE),
               ("Electricity & heat", ["electricity", "heat"], ORANGE),
               ("Circular technologies", ["circular tech"], AQUA),
               ("Water, residues & transport", ["water", "residues", "transport"], YELLOW),
               ("External supply", ["external supply"], EXT)]
    ggroups = [("Grid electricity", ["grid electricity"], ORANGE),
               ("Gas heat", ["gas heat"], MAGENTA),
               ("Other local (waste heat, PV, residues, transport)", ["waste heat", "PV life-cycle", "residues", "transport"], AQUA),
               ("External supply", ["external supply"], EXT)]
    rows = []
    for k in names:
        s = keys[k]
        r = {"solution": KEY_LABEL[k]}
        for lab, parts, _ in cgroups:
            r["cost_meur: " + lab] = sum(s["cost_breakdown"][p] for p in parts) / 1e6
        for lab, parts, _ in ggroups:
            r["ghg_kt: " + lab] = sum(s["ghg_breakdown"][p] for p in parts) / 1e6
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "fig3_breakdown_table.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    y = np.arange(len(df))[::-1]
    for ax, groups, prefix, title, unit in [(a1, cgroups, "cost_meur: ", "Annual cost by component", "million EUR/yr"),
                                            (a2, ggroups, "ghg_kt: ", "GHG emissions by source", "kt CO₂e/yr")]:
        left = np.zeros(len(df))
        for lab, _, color in groups:
            w = df[prefix + lab].clip(lower=0).to_numpy()
            ax.barh(y, w, left=left, color=color, height=0.62, edgecolor="white", linewidth=2, label=lab)
            left += w
        tot = df[[c for c in df.columns if c.startswith(prefix)]].sum(1).to_numpy()
        for yi, t in zip(y, tot):
            ax.text(t + tot.max() * 0.01, yi, f"{t:.1f}", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, tot.max() * 1.12)
        ax.set_xlabel(unit)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)
    a1.set_yticks(y, df.solution)
    fig.tight_layout()
    _save(fig, "fig3_cost_ghg_breakdown.png")


# ---------------------------------------------------------------- 4. scenarios
def fig_scenarios():
    f = pd.read_csv(RES / "scenario_fronts.csv")
    s = pd.read_csv(RES / "scenario_summary.csv")
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    for name, g in f.groupby("scenario", sort=False):
        g = g.sort_values("cost_meur")
        col = SCEN_COLORS.get(name, INK2)
        ax.plot(g.cost_meur, g.ghg_kt, "-o", color=col, lw=2, ms=6, mec="white", mew=1.2, zorder=3,
                label=g.label.iloc[0])
    ax.set_xlabel("Total annual cost (million EUR/yr)")
    ax.set_ylabel("GHG emissions (kt CO₂e/yr)")
    refs = s[["ref_cost_meur", "ref_ghg_kt"]].drop_duplicates()
    for _, r in refs.iterrows():
        ax.scatter([r.ref_cost_meur], [r.ref_ghg_kt], marker="s", s=90, color=INK2, edgecolors="white",
                   linewidths=1.2, zorder=4)
        ax.annotate("Today: all external supply", (r.ref_cost_meur, r.ref_ghg_kt), xytext=(10, 6),
                    textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_title("Cost–emission fronts under four scenarios")
    ax.legend(loc="upper right")
    fig.text(0.0, -0.02, "Lines: efficient designs (water not constrained). External-supply prices are held "
             "constant across scenarios, so 'today' is the same point in all four.", color=INK2, fontsize=8.5)
    _save(fig, "fig4_scenarios.png")


# ---------------------------------------------------------------- 5. network map
def fig_network(keys, key="climate_best_same_cost"):
    sol = keys[key]
    sites = pd.read_csv(DATA / "sites.csv").set_index("site")
    cust = pd.read_csv(DATA / "customers.csv").set_index("customer")
    fig, ax = plt.subplots(figsize=(8.6, 5.7))
    site_off = {"S1": (10, 6, "left"), "S2": (-12, 4, "right"), "S3": (8, -30, "left"), "S4": (10, 6, "left"),
                "S5": (10, 6, "left")}
    cust_off = {"C1": (0, 9, "center"), "C2": (10, -3, "left"), "C5": (0, -16, "center")}
    ship = {tuple(k.split("|")): v for k, v in sol["shipments_kg"].items()}
    vmax = max(ship.values()) if ship else 1
    for (i, j), v in ship.items():
        ax.plot([sites.x_km[i], cust.x_km[j]], [sites.y_km[i], cust.y_km[j]], color=SEQ[2],
                lw=0.6 + 5 * v / vmax, alpha=0.9, zorder=1, solid_capstyle="round")
    ax.scatter(cust.x_km, cust.y_km, s=60 + 900 * cust.demand_share, color=INK2, edgecolors="white",
               linewidths=1.5, zorder=3)
    for j, r in cust.iterrows():
        dx, dy, ha = cust_off.get(j, (0, -16, "center"))
        ax.annotate(r["name"], (r.x_km, r.y_km), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    fontsize=7.5, color=INK2, zorder=6)
    open_sites = set(sol["open_sites"])
    for i, r in sites.iterrows():
        is_open = i in open_sites
        ax.scatter([r.x_km], [r.y_km], marker="s", s=170, color=BLUE if is_open else "white",
                   edgecolors=BLUE if is_open else AXIS, linewidths=1.6, zorder=4)
        lines = [f"{i} {r['name']}"]
        if is_open:
            mods = sol["modules"]
            gh, vf = mods.get(f"{i}|GH", 0), mods.get(f"{i}|VF", 0)
            built = []
            if gh:
                built.append(f"{gh} ha greenhouse")
            if vf:
                built.append(f"{vf * 2000:,} m² vertical farm")
            lines.append(", ".join(built))
            tech = [t.split("|")[1] for t in sol["tech"] if t.startswith(i + "|")]
            names = {"PV": f"PV {sol['pv_kwp'].get(i, 0):,.0f} kWp", "WH": "waste heat", "RW": "water recirc.",
                     "RV": "digester"}
            if tech:
                lines.append(" + ".join(names[t] for t in ["PV", "WH", "RW", "RV"] if t in tech))
        else:
            lines.append("not opened")
        dx, dy, ha = site_off.get(i, (10, 6, "left"))
        ax.annotate("\n".join(lines), (r.x_km, r.y_km), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    fontsize=7.8, color=INK if is_open else INK2, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax.set_aspect("equal")
    ax.set_xlim(0, 72)
    ax.set_ylim(0, 46)
    ax.set_xlabel("km")
    ax.set_ylabel("km")
    c, g, w = _obj(sol)
    ax.set_title(f"{KEY_LABEL[key]}: network design")
    ext = 1 - sol["kpi"]["local_share_total"]
    fig.text(0.0, -0.01, f"Blue squares: opened sites; grey dots: customers (size = demand); line width = annual "
             f"flow. Cost {c:.1f} M EUR/yr, {g:.2f} kt CO₂e/yr, {w:.0f} thousand m³. "
             f"{ext:.0%} of demand still comes from external supply.", color=INK2, fontsize=8.2, wrap=True)
    _save(fig, "fig5_network_map.png")


# ---------------------------------------------------------------- 6. monthly supply
def fig_monthly(keys, key="climate_best_same_cost"):
    sol = keys[key]
    crops = ["tomato", "lettuce", "herbs"]
    months = range(1, 13)
    rows = []
    for c in crops:
        for t in months:
            rows.append({"crop": c, "month": t,
                         "greenhouse_t": sol["monthly_local_by_facility_kg"].get(f"{c}|{t}|GH", 0) / 1e3,
                         "vertical_farm_t": sol["monthly_local_by_facility_kg"].get(f"{c}|{t}|VF", 0) / 1e3,
                         "external_t": sol["monthly_external_kg"].get(f"{c}|{t}", 0) / 1e3})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "fig6_monthly_supply_table.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, c in zip(axes, crops):
        d = df[df.crop == c]
        bottom = np.zeros(12)
        for col, color, lab in [("greenhouse_t", BLUE, "Greenhouse"), ("vertical_farm_t", ORANGE, "Vertical farm"),
                                ("external_t", EXT, "External supply")]:
            ax.bar(d.month, d[col], bottom=bottom, color=color, width=0.78, edgecolor="white", linewidth=1.5,
                   label=lab)
            bottom += d[col].to_numpy()
        ax.set_xticks(list(months), list("JFMAMJJASOND"))
        ax.grid(axis="x", visible=False)
        ax.set_title(c.capitalize())
        ax.set_ylabel("tonnes per month" if c == "tomato" else "")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.suptitle(f"Monthly supply by source – {KEY_LABEL[key]}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig6_monthly_supply.png")


# ---------------------------------------------------------------- 7. scaling
def fig_scaling():
    p = RES / "scaling.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    opt = df[df.status == "optimal"]
    lim = df[df.status != "optimal"]
    ax.scatter(opt.variables, opt.solve_s, s=60, color=BLUE, edgecolors="white", linewidths=1.2, zorder=3,
               label="solved to optimality")
    if len(lim):
        ax.scatter(lim.variables, lim.solve_s, s=60, facecolors="white", edgecolors=BLUE, linewidths=1.8,
                   zorder=3, label="stopped at time limit")
    g = df.groupby(["sites", "customers", "variables"])
    med = g.solve_s.median().reset_index()
    med["all_optimal"] = g.status.apply(lambda s: bool((s == "optimal").all())).to_numpy()
    solved = med[med.all_optimal]
    ax.plot(solved.variables, solved.solve_s, color=BLUE, lw=2, zorder=2)
    capped = med[~med.all_optimal]
    if len(solved) and len(capped):
        last = solved.iloc[-1]
        for _, r in capped.iterrows():   # dashed: the true solve time is longer than the time limit
            ax.plot([last.variables, r.variables], [last.solve_s, r.solve_s], color=BLUE, lw=2, ls=(0, (3, 3)),
                    zorder=2)
    for _, r in med.iterrows():
        txt = f"{int(r.sites)} sites × {int(r.customers)} customers"
        if not r.all_optimal:
            gap = df[(df.sites == r.sites) & (df.customers == r.customers)].gap.max()
            txt += f"\ntime limit, gap {gap:.2%}"
        ax.annotate(txt, (r.variables, r.solve_s), xytext=(-10, 6), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(top=df.solve_s.max() * 4)
    ax.set_xlabel("Model variables (log scale)")
    ax.set_ylabel("Solve time, s (log scale)")
    ax.set_title("Scaling: single-objective solve time (SCIP via OR-Tools)")
    ax.legend(loc="lower right")
    _save(fig, "fig7_scaling.png")


def make_all():
    _style()
    front, keys = _load()
    fig_pareto(front, keys)
    fig_key_solutions(keys)
    fig_breakdown(keys)
    if (RES / "scenario_fronts.csv").exists():
        fig_scenarios()
    fig_network(keys)
    fig_monthly(keys)
    fig_scaling()


if __name__ == "__main__":
    make_all()
