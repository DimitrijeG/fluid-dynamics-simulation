import argparse
import sim.geometry as geo
from sim.lbm import SimulationConfig, init_state, step, macroscopic
from sim.lbm_parallel import ParallelLBM
from sim.snapshot import SnapshotBuffer


PRESETS = {
    "0012": geo.naca0012,
    "0015": geo.naca0015,
    "2412": geo.naca2412,
    "2415": geo.naca2415,
    "4412": geo.naca4412,
    "6409": geo.naca6409,
}


def build_obstacle(args, cfg: SimulationConfig):
    fn = PRESETS.get(args.naca)
    if fn is None:
        raise ValueError(f"Unknown preset '{args.naca}'. Choose from: {', '.join(PRESETS)}")
    return fn(cfg.nx, cfg.ny, angle_deg=args.angle, chord=args.chord)


def run(cfg: SimulationConfig, obstacle, full_precision: bool = False):
    state = init_state(cfg, obstacle)
    buf   = SnapshotBuffer(cfg.nx, cfg.ny, cfg.steps, cfg.save_every, full_precision)

    for t in range(cfg.steps):
        rho, ux, uy = step(state, cfg)
        if t % cfg.save_every == 0:
            buf.add(t, ux, uy, rho)
        if t % 500 == 0:
            buf.report(t, cfg.steps)

    rho, ux, uy = macroscopic(state.f) # final iteration without step
    buf.add(cfg.steps, ux, uy, rho)

    print(f"simulation done  |  buffer {buf.size_mb():.1f} MB  |  flushing …")
    buf.flush(state.obstacle, cfg.output_dir)


def run_parallel(cfg: SimulationConfig, obstacle, num_workers: int, full_precision: bool = False):
    buf = SnapshotBuffer(cfg.nx, cfg.ny, cfg.steps, cfg.save_every, full_precision)
    with ParallelLBM(cfg, obstacle, num_workers) as lbm:
        for t in range(cfg.steps):
            rho, ux, uy = lbm.step()
            if t % cfg.save_every == 0:
                buf.add(t, ux, uy, rho)
            if t % 500 == 0:
                buf.report(t, cfg.steps)
        rho, ux, uy = macroscopic(lbm.f)
        buf.add(cfg.steps, ux, uy, rho)
    print(f"simulation done  |  buffer {buf.size_mb():.1f} MB  |  flushing …")
    buf.flush(obstacle, cfg.output_dir)


def main():
    d = SimulationConfig(nx=400, ny=100, steps=2500, tau=0.53, u_in=0.15, output_dir="../simulations/latest")   # defaults

    parser = argparse.ArgumentParser(description="LBM airfoil simulation")
    parser.add_argument("--naca",      default="2412",
                        help=f"NACA preset ({', '.join(PRESETS)})  [%(default)s]")
    parser.add_argument("--angle",     type=float, default=12.0,
                        help="angle of attack in degrees  [%(default)s]")
    parser.add_argument("--tau",       type=float, default=d.tau,
                        help="relaxation time, nu=(tau-0.5)/3  [%(default)s]")
    parser.add_argument("--velocity",      type=float, default=d.u_in,  dest="u_in",
                        help="inlet velocity (lattice units)  [%(default)s]")
    parser.add_argument("--steps",     type=int,   default=d.steps)
    parser.add_argument("--save-every",type=int,   default=d.save_every, dest="save_every")
    parser.add_argument("--nx",        type=int,   default=d.nx)
    parser.add_argument("--ny",        type=int,   default=d.ny)
    parser.add_argument("--out",       default=d.output_dir, dest="output_dir")
    parser.add_argument("--chord",     type=int,   default=160,
                        help="chord length in lattice cells  [%(default)s]")
    parser.add_argument("--workers",   type=int, default=1,
                        help="worker processes (1 = sequential)  [%(default)s]")
    parser.add_argument("--full-precision", action="store_true", dest="full_precision",
                        help="save snapshots as f64 instead of f32")
    args = parser.parse_args()

    if args.tau <= 0.5:
        raise SystemExit(f"error: --tau must be > 0.5 for LBM stability (got {args.tau})")

    cfg = SimulationConfig(
        nx=args.nx, ny=args.ny,
        tau=args.tau, u_in=args.u_in,
        steps=args.steps, save_every=args.save_every,
        output_dir=args.output_dir,
    )

    nu = (cfg.tau - 0.5) / 3
    print(f"NACA {args.naca.upper()}  |  AoA {args.angle}°  |  "
          f"tau {cfg.tau}  u_in {cfg.u_in}  |  "
          f"Re ≈ {cfg.u_in * args.chord / nu:.0f}  |  "
          f"{cfg.steps} steps")

    obstacle = build_obstacle(args, cfg)
    if args.workers > 1:
        print(f"parallel  |  workers {args.workers}")
        run_parallel(cfg, obstacle, args.workers, args.full_precision)
    else:
        run(cfg, obstacle, args.full_precision)


if __name__ == "__main__":
    main()
