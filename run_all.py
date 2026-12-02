"""Run every experiment and rebuild all figures.

    python run_all.py              # everything (roughly 20 minutes on a laptop)
    python run_all.py --quick      # coarser grids and smaller scaling test (about 6 minutes)
    python run_all.py --figures    # only redraw figures from existing ./results
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cea_opt import experiments, plots  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if not a.figures:
        if a.quick:
            experiments.run_pareto(grid={"ghg": 6, "water": 3})
            experiments.run_scenarios(grid_ghg=8)
            experiments.run_scaling(plan=(((5, 8), (1,)), ((10, 16), (1,)), ((20, 32), (1,))))
        else:
            experiments.run_pareto()
            experiments.run_scenarios()
            experiments.run_scaling()
    plots.make_all()
    print(f"done in {time.perf_counter() - t0:.0f}s; results in ./results")


if __name__ == "__main__":
    main()
