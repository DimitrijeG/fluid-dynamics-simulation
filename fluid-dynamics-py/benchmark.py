"""
Scaling benchmark for the LBM simulation.

Strong scaling (Amdahl's law):
    Fixed grid nx=800 ny=200, vary workers 1..N, measure step-loop wall time.

Weak scaling (Gustafson's law):
    Base workload 400x100 per worker. Grow nx proportionally, ny fixed at 100.
    Workers 1→nx=400, 2→nx=800, 4→nx=1600, 6→nx=2400, 8→nx=3200.

Usage:
    uv run benchmark.py --mode strong --workers 1,2,4,6,8 --runs 30
    uv run benchmark.py --mode weak   --workers 1,2,4,6,8 --runs 30
    uv run benchmark.py --mode both   --workers 1,2,4,6,8 --runs 30
"""
import argparse
import csv
import os
import statistics
import time
from pathlib import Path

import sim.geometry as geo
from sim.lbm import SimulationConfig, init_state, step
from sim.lbm_parallel import ParallelLBM

BENCH_STEPS   = 500
BASE_NX       = 400
BASE_NY       = 100
STRONG_NX     = 800
STRONG_NY     = 200
OUTPUT_CSV    = "benchmark_results.csv"


# ── timing helpers ────────────────────────────────────────────────────────────

def _time_sequential(cfg: SimulationConfig, obstacle) -> float:
    """Return wall time (seconds) for BENCH_STEPS sequential steps."""
    state = init_state(cfg, obstacle)
    t0 = time.perf_counter()
    for _ in range(cfg.steps):
        step(state, cfg)
    return time.perf_counter() - t0


def _time_parallel(cfg: SimulationConfig, obstacle, num_workers: int) -> float:
    """Return wall time (seconds) for BENCH_STEPS parallel steps."""
    with ParallelLBM(cfg, obstacle, num_workers) as lbm:
        t0 = time.perf_counter()
        for _ in range(cfg.steps):
            lbm.step()
        return time.perf_counter() - t0


def _make_cfg(nx: int, ny: int) -> SimulationConfig:
    return SimulationConfig(
        nx=nx, ny=ny, tau=0.53, u_in=0.15,
        steps=BENCH_STEPS, output_dir="/dev/null",
    )


def _make_obstacle(cfg: SimulationConfig):
    return geo.naca2412(cfg.nx, cfg.ny, angle_deg=12.0)


# ── single config runner ──────────────────────────────────────────────────────

def run_config(mode: str, workers: int, nx: int, ny: int,
               runs: int, writer: csv.DictWriter) -> list[float]:
    cfg      = _make_cfg(nx, ny)
    obstacle = _make_obstacle(cfg)
    label    = "sequential" if workers == 1 else "parallel"
    times    = []

    for run_id in range(runs):
        if workers == 1:
            elapsed = _time_sequential(cfg, obstacle)
        else:
            elapsed = _time_parallel(cfg, obstacle, workers)
        times.append(elapsed)
        writer.writerow(dict(
            scaling=mode, mode=label, workers=workers,
            nx=nx, ny=ny, run_id=run_id, time_s=f"{elapsed:.6f}",
        ))
        print(f"  run {run_id+1:3d}/{runs}  {elapsed:.3f}s", end="\r", flush=True)

    print()
    return times


# ── summary printer ───────────────────────────────────────────────────────────

def _summary(times: list[float], workers: int, nx: int, ny: int,
             baseline_mean: float | None) -> None:
    mean = statistics.mean(times)
    std  = statistics.stdev(times) if len(times) > 1 else 0.0
    lo   = mean - 2 * std
    hi   = mean + 2 * std
    out  = [t for t in times if not (lo <= t <= hi)]
    speedup = f"  speedup {baseline_mean/mean:.2f}×" if baseline_mean else ""
    print(f"  workers={workers}  nx={nx}×{ny}  "
          f"mean={mean:.3f}s  std={std:.3f}s  "
          f"outliers={len(out)}{speedup}")


# ── scaling experiments ───────────────────────────────────────────────────────

def strong_scaling(worker_list: list[int], runs: int, writer: csv.DictWriter):
    print(f"\n=== Strong scaling  nx={STRONG_NX} ny={STRONG_NY}  "
          f"{BENCH_STEPS} steps  {runs} runs each ===")
    baseline_mean = None
    for w in worker_list:
        print(f"\nworkers={w}")
        times = run_config("strong", w, STRONG_NX, STRONG_NY, runs, writer)
        _summary(times, w, STRONG_NX, STRONG_NY, baseline_mean)
        if baseline_mean is None:
            baseline_mean = statistics.mean(times)


def weak_scaling(worker_list: list[int], runs: int, writer: csv.DictWriter):
    print(f"\n=== Weak scaling  base={BASE_NX}×{BASE_NY}/worker  "
          f"{BENCH_STEPS} steps  {runs} runs each ===")
    baseline_mean = None
    for w in worker_list:
        nx = BASE_NX * w
        print(f"\nworkers={w}  nx={nx}")
        times = run_config("weak", w, nx, BASE_NY, runs, writer)
        _summary(times, w, nx, BASE_NY, baseline_mean)
        if baseline_mean is None:
            baseline_mean = statistics.mean(times)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="LBM scaling benchmark")
    parser.add_argument("--mode",    choices=["strong", "weak", "both"], default="both")
    parser.add_argument("--workers", default="1,2,4,6,8",
                        help="comma-separated worker counts  [%(default)s]")
    parser.add_argument("--runs",    type=int, default=30,
                        help="repetitions per configuration  [%(default)s]")
    parser.add_argument("--out",     default=OUTPUT_CSV,
                        help="output CSV path  [%(default)s]")
    args = parser.parse_args()

    worker_list = [int(w) for w in args.workers.split(",")]
    csv_path    = Path(args.out)
    write_header = not csv_path.exists()

    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["scaling", "mode", "workers", "nx", "ny", "run_id", "time_s"]
        )
        if write_header:
            writer.writeheader()

        if args.mode in ("strong", "both"):
            strong_scaling(worker_list, args.runs, writer)
        if args.mode in ("weak", "both"):
            weak_scaling(worker_list, args.runs, writer)

    print(f"\nresults saved: {csv_path}")


if __name__ == "__main__":
    main()
