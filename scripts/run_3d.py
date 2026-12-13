"""Create one 3-D Darcy / Pollock reference archive."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.flow3d import run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, metavar=("NZ", "NY", "NX"),
                        default=(8, 12, 20))
    parser.add_argument("--spacing", type=float, nargs=3, metavar=("DX", "DY", "DZ"),
                        default=(1., 1., 1.))
    parser.add_argument("--std", type=float, default=.8, help="natural log conductivity SD")
    parser.add_argument("--correlation-length", type=float, default=2., help="in physical units")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--porosity", type=float, default=.3)
    parser.add_argument("--head-left", type=float, default=1.)
    parser.add_argument("--head-right", type=float, default=0.)
    parser.add_argument("--k-field", type=Path, help="3-D scalar K (.npy); overrides generation")
    parser.add_argument("--launch-factor", type=int, default=1,
                        help="subdivide each inlet cell into an F-by-F grid of release points")
    parser.add_argument("--summary-only", dest="save_paths", action="store_false",
                        help="store only the fastest sampled trajectory, not every crossing")
    parser.add_argument("--output", type=Path, required=True, help="output .npz path")
    args = vars(parser.parse_args())
    output = args.pop("output")
    if args["k_field"] is not None:
        args["k_field"] = np.load(args["k_field"], allow_pickle=False)
    case = run_case(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.savez_compressed(stream, **case)
    print(f"Saved {output}: K shape (nz,ny,nx)={case['head'].shape}, "
          f"relative imbalance={case['relative_imbalance']:.3g}, "
          f"all vx > 0: {case['all_vx_positive']}, "
          f"outlet arrivals={np.count_nonzero(case['status'] == 0)}/{case['status'].size}, "
          f"fastest inlet launch={case['travel_time'].min():.8g}")


if __name__ == "__main__":
    main()
