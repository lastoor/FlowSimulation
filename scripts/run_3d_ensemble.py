"""Compare regular and locally refined passive inlet launches in 3-D fields."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.flow3d import generate_logk, solve_flow
from simulation.flow3d.fastest import fastest_inlet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, metavar=("NZ", "NY", "NX"),
                        default=(80, 80, 100))
    parser.add_argument("--seed", type=int, default=123, help="first consecutive seed")
    parser.add_argument("--count", type=int, default=10, help="number of realizations")
    parser.add_argument("--std", type=float, default=.55)
    parser.add_argument("--correlation-length", type=float, default=1.8)
    parser.add_argument("--porosity", type=float, default=.3)
    parser.add_argument("--factors", type=int, nargs="+", default=(1, 4, 8),
                        help="release f-by-f subface centers per inlet cell for each f")
    parser.add_argument("--basins", type=int, default=64, help="local search starts")
    parser.add_argument("--refinements", type=int, default=6)
    parser.add_argument("--separation", type=float, default=5., help="inlet cell widths")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seed, args.seed + args.count):
        params = dict(seed=seed, std=args.std, correlation_length=args.correlation_length)
        logk = generate_logk(args.shape, **params)
        case = solve_flow(np.exp(logk), porosity=args.porosity)
        pt = fastest_inlet(case, factors=args.factors, basins=args.basins,
                           refinements=args.refinements, separation=args.separation)
        np.savez(args.output_dir / f"flow_{seed}.npz", **case, **params)
        np.savez(args.output_dir / f"pt_{seed}.npz", seed=seed, **pt)
        print(f"Seed {seed}: relative imbalance {case['relative_imbalance']:.3g}, "
              f"arrivals {pt['n_arrived']}/{pt['n_launched']}, "
              f"fastest sampled time {pt['fastest_path_time'][-1]:.10g}", flush=True)


if __name__ == "__main__":
    main()
