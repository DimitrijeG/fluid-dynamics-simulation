import argparse
import math
import time
import fluid_dynamics as fd
from fluid_dynamics import SimulationConfig, ParallelLBM


REPEATS = 30
PRESETS = {
    "0012": fd.naca0012,
    "0015": fd.naca0015,
    "2412": fd.naca2412,
    "2415": fd.naca2415,
    "4412": fd.naca4412,
    "6409": fd.naca6409,
}


def benchmark_parallel(cfg: SimulationConfig, obstacle, num_workers: int, warmup: int) -> None:
    times: list[float] = []
    seq_fractions: list[float] = []

    def median(xs: list[float]) -> float:
        n = len(xs)
        mid = n // 2
        if n % 2 == 0:
            return (xs[mid - 1] + xs[mid]) / 2.0
        return xs[mid]

    def find_iqr_outliers(xs: list[float]) -> list[float]:
        if len(xs) < 4:
            return []

        sorted_xs = sorted(xs)
        n = len(sorted_xs)
        lower_half = sorted_xs[: n // 2]
        upper_half = sorted_xs[(n + 1) // 2 :]

        q1 = median(lower_half)
        q3 = median(upper_half)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        return [x for x in xs if x < lower_bound or x > upper_bound]

    for run_idx in range(REPEATS):
        with ParallelLBM(cfg, obstacle, num_workers) as lbm:
            # Warmup - excluded from measured stats
            for _ in range(warmup):
                lbm.step()

            lbm.stats.reset()

            t0 = time.perf_counter()
            for _ in range(cfg.steps):
                lbm.step()
            wall = time.perf_counter() - t0

            times.append(wall)
            seq_fractions.append(lbm.stats.sequential_fraction)

            print(
                f"run {run_idx + 1:2d}: "
                f"{wall:.3f}s  ({wall / cfg.steps * 1000:.2f} ms/step)"
            )

    mean_exec = sum(times) / REPEATS
    std_exec = math.sqrt(sum((t - mean_exec) ** 2 for t in times) / (REPEATS - 1))
    mean_seq_fraction = sum(seq_fractions) / REPEATS
    outliers = find_iqr_outliers(times)

    print()
    print(
        f"parallel ({num_workers}w) wall time: "
        f"{mean_exec:.3f}s  ({mean_exec / cfg.steps * 1000:.2f} ms/step)"
    )
    print(f"  std dev = {std_exec:.3f}s")
    print(
        f"  sequential fraction f_s = "
        f"{mean_seq_fraction:.4f}  ({100 * mean_seq_fraction:.2f}%)"
    )
    print(f"  outliers: {len(outliers)} (values: {outliers})")


def main():
    d = SimulationConfig(nx=400, ny=100, steps=200, tau=0.53, u_in=0.15, output_dir="")

    parser = argparse.ArgumentParser(description="LBM sequential-fraction benchmark")
    parser.add_argument("--naca",    default="2412", choices=list(PRESETS))
    parser.add_argument("--angle",   type=float, default=12.0)
    parser.add_argument("--chord",   type=int,   default=160)
    parser.add_argument("--tau",     type=float, default=d.tau)
    parser.add_argument("--nx",      type=int,   default=d.nx)
    parser.add_argument("--ny",      type=int,   default=d.ny)
    parser.add_argument("--steps",   type=int,   default=d.steps,
                        help="measured steps (default %(default)s)")
    parser.add_argument("--warmup",  type=int,   default=10,
                        help="warmup steps excluded from timing (default %(default)s)")
    parser.add_argument("--workers", type=int,   default=1,
                        help="worker processes: 1=sequential, >1=parallel (default %(default)s)")
    args = parser.parse_args()

    cfg = SimulationConfig(
        nx=args.nx, ny=args.ny,
        tau=args.tau, u_in=0.15,
        steps=args.steps, output_dir="",
    )
    obstacle = PRESETS[args.naca](cfg.nx, cfg.ny, angle_deg=args.angle, chord=args.chord)

    nu = (cfg.tau - 0.5) / 3
    print(f"NACA {args.naca.upper()}  AoA {args.angle}°  "
          f"grid {cfg.nx}x{cfg.ny}  steps {cfg.steps}  warmup {args.warmup}  "
          f"workers {args.workers}  Re~{0.15*args.chord/nu:.0f}")

    benchmark_parallel(cfg, obstacle, args.workers, args.warmup)


if __name__ == "__main__":
    main()
