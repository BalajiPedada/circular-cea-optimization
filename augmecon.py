"""Multi-objective solution methods on top of CEAModel.

* Lexicographic payoff table  -> ideal and (approximate) nadir point
* AUGMECON2 (Mavrotas & Florios, 2013): augmented epsilon-constraint method with
  lexicographic slack terms and the "bypass" rule that skips redundant grid points.
  It returns only efficient (Pareto-optimal) solutions, unlike the plain epsilon-constraint
  method, which can return weakly efficient ones.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from .model import OBJECTIVES, CEAModel


def payoff_table(model: CEAModel, objectives=OBJECTIVES, rel_tol: float = 1e-7) -> pd.DataFrame:
    """Row k: objective values when optimising objective k first, then the others in order
    (lexicographic), so each row is an efficient solution."""
    rows = {}
    for k in objectives:
        model.clear_limits()
        seq = [k] + [o for o in objectives if o != k]
        for o in seq:
            model.set_objective({o: 1.0})
            if not model.solve():
                raise RuntimeError(f"payoff table: solve failed for {o} ({model.status_name})")
            vals = model.objective_values()          # read before the model is modified again
            model.set_upper(o, vals[o] + abs(vals[o]) * rel_tol + 1e-6)
        rows[k] = vals
    model.clear_limits()
    return pd.DataFrame(rows).T[list(objectives)]


def augmecon2(model: CEAModel, primary: str = "cost", constrained=("ghg", "water"),
              grid: dict | None = None, eps: float = 1e-3, keep_solutions: bool = True,
              log=print) -> dict:
    """AUGMECON2 for minimisation.

    min f_p - eps * r_p * sum_k 10^-(k) * s_k / r_k
    s.t. f_k + s_k = e_k for k in constrained, s_k >= 0
    e_k runs over an equidistant grid from the nadir (loose) to the ideal (tight).
    The term r_p (range of the primary objective) puts the augmentation on the same
    scale as f_p so it is not lost inside the solver's optimality tolerance.
    """
    t0 = time.perf_counter()
    objs = [primary, *constrained]
    pt = payoff_table(model, objs)
    ideal = {k: pt[k].min() for k in objs}
    nadir = {k: pt[k].max() for k in objs}
    rng = {k: max(nadir[k] - ideal[k], 1e-9) for k in objs}
    grid = grid or {k: 10 for k in constrained}
    step = {k: rng[k] / grid[k] for k in constrained}
    slack_w = {k: -eps * rng[primary] * 10.0 ** (-idx) / rng[k] for idx, k in enumerate(constrained)}

    inner, outer = constrained[0], list(constrained[1:])
    outer_points = [()]
    for k in outer:  # cartesian product over outer objectives
        outer_points = [op + (g,) for op in outer_points for g in range(grid[k] + 1)]

    points, n_solves, n_infeasible = [], 0, 0
    for op in outer_points:
        i = 0
        while i <= grid[inner]:
            model.clear_limits()
            e_vals = {inner: nadir[inner] - i * step[inner]}
            for k, g in zip(outer, op):
                e_vals[k] = nadir[k] - g * step[k]
            for k, e in e_vals.items():
                model.set_epsilon(k, e)
            model.set_objective({primary: 1.0}, slack_weights=slack_w)
            ok = model.solve()
            n_solves += 1
            if not ok:
                n_infeasible += 1
                break                     # tighter e_inner is infeasible as well -> next outer point
            vals = model.objective_values()
            s_inner = model.slack[inner].solution_value()
            rec = {**vals, **{f"eps_{k}": v for k, v in e_vals.items()}, "grid_inner": i,
                   "grid_outer": op, "solve_s": model.last_solve_time_s}
            if keep_solutions:
                rec["solution"] = model.extract()
            points.append(rec)
            bypass = int(math.floor(s_inner / step[inner] + 1e-9))
            i += 1 + bypass
    model.clear_limits()

    front = _non_dominated(points, objs)
    log(f"AUGMECON2: {n_solves} MILPs ({n_infeasible} infeasible), {len(points)} solutions, "
        f"{len(front)} unique efficient points, {time.perf_counter() - t0:.1f}s")
    return {"payoff": pt, "ideal": ideal, "nadir": nadir, "points": points, "front": front,
            "n_solves": n_solves, "runtime_s": time.perf_counter() - t0}


def _non_dominated(points: list[dict], objs, rel_tol: float = 1e-5) -> list[dict]:
    """Remove duplicates and dominated points (tolerance relative to each objective's range)."""
    if not points:
        return []
    arr = np.array([[p[k] for k in objs] for p in points])
    span = np.maximum(arr.max(0) - arr.min(0), 1e-9)
    keep = []
    for a in range(len(arr)):
        dominated = False
        for b in range(len(arr)):
            if a == b:
                continue
            better_eq = np.all(arr[b] <= arr[a] + rel_tol * span)
            strictly = np.any(arr[b] < arr[a] - rel_tol * span)
            if better_eq and strictly:
                dominated = True
                break
        if not dominated:
            dup = any(np.all(np.abs(arr[a] - arr[c]) <= rel_tol * span) for c in keep)
            if not dup:
                keep.append(a)
    front = [points[a] for a in keep]
    return sorted(front, key=lambda p: tuple(p[k] for k in objs[1:]))


def compromise(front: list[dict], objs=OBJECTIVES) -> int:
    """Index of the front point closest (Euclidean, range-normalised) to the ideal point."""
    arr = np.array([[p[k] for k in objs] for p in front])
    lo, hi = arr.min(0), arr.max(0)
    norm = (arr - lo) / np.maximum(hi - lo, 1e-9)
    return int(np.argmin(np.sqrt((norm ** 2).sum(1))))
