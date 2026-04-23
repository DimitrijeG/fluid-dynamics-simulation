use std::time::Instant;

use clap::Parser;
use fluid_dynamics_rs::geometry;
use fluid_dynamics_rs::lbm::{init_state, macroscopic, step, SimulationConfig};
use fluid_dynamics_rs::lbm_parallel::ParallelLBM;
use fluid_dynamics_rs::snapshot::SnapshotBuffer;

#[derive(Parser)]
#[command(name = "fluid-dynamics-rs", about = "LBM airfoil simulation")]
struct Args {
    #[arg(long, default_value = "2412", help = "NACA preset [0012|0015|2412|2415|4412|6409]")]
    naca: String,
    #[arg(long, default_value_t = 12.0,  help = "angle of attack in degrees")]
    angle: f64,
    #[arg(long, default_value_t = 0.53,  help = "relaxation time, nu=(tau-0.5)/3")]
    tau: f64,
    #[arg(long, default_value_t = 0.15,  help = "inlet velocity (lattice units)")]
    velocity: f64,
    #[arg(long, default_value_t = 2500)]
    steps: usize,
    #[arg(long, default_value_t = 1)]
    save_every: usize,
    #[arg(long, default_value_t = 400)]
    nx: usize,
    #[arg(long, default_value_t = 100)]
    ny: usize,
    #[arg(long, default_value = "../simulations/latest")]
    out: String,
    #[arg(long, default_value_t = 160,   help = "chord length in lattice cells")]
    chord: usize,
    #[arg(long, default_value_t = 1,     help = "worker threads (1 = sequential)")]
    workers: usize,
    #[arg(long, help = "save snapshots as f64 instead of f32")]
    full_precision: bool,
}

fn build_obstacle(naca: &str, nx: usize, ny: usize, angle_deg: f64, chord: usize) -> Vec<bool> {
    match naca {
        "0012" => geometry::naca0012(nx, ny, angle_deg, chord),
        "0015" => geometry::naca0015(nx, ny, angle_deg, chord),
        "2412" => geometry::naca2412(nx, ny, angle_deg, chord),
        "2415" => geometry::naca2415(nx, ny, angle_deg, chord),
        "4412" => geometry::naca4412(nx, ny, angle_deg, chord),
        "6409" => geometry::naca6409(nx, ny, angle_deg, chord),
        other => {
            eprintln!("error: unknown NACA preset '{other}'. Choose from: 0012, 0015, 2412, 2415, 4412, 6409");
            std::process::exit(1);
        }
    }
}

fn run(cfg: &SimulationConfig, obstacle: Vec<bool>, buf: &mut SnapshotBuffer) {
    let mut state = init_state(cfg, obstacle);
    let t0 = Instant::now();
    for t in 0..cfg.steps {
        let (rho, ux, uy) = step(&mut state, cfg);
        if t % cfg.save_every == 0 { buf.add(t, &ux, &uy, &rho); }
        if t % 500 == 0 { buf.report(t, cfg.steps); }
    }
    let (rho, ux, uy) = macroscopic(&state);
    buf.add(cfg.steps, &ux, &uy, &rho);
    println!("simulation done in {:.2}s", t0.elapsed().as_secs_f64());
    buf.flush(&state.obstacle, &cfg.output_dir).expect("failed to write snapshots");
}

fn run_parallel(cfg: &SimulationConfig, obstacle: Vec<bool>, buf: &mut SnapshotBuffer, workers: usize) {
    let mut lbm = ParallelLBM::new(cfg.clone(), obstacle, workers);
    let t0 = Instant::now();
    for t in 0..cfg.steps {
        let (rho, ux, uy) = lbm.step();
        if t % cfg.save_every == 0 { buf.add(t, ux, uy, rho); }
        if t % 500 == 0 { buf.report(t, cfg.steps); }
    }
    let (rho, ux, uy) = macroscopic(&lbm.state);
    buf.add(cfg.steps, &ux, &uy, &rho);
    println!("simulation done in {:.2}s", t0.elapsed().as_secs_f64());
    buf.flush(&lbm.state.obstacle, &cfg.output_dir).expect("failed to write snapshots");
}

fn main() {
    let args = Args::parse();

    if args.tau <= 0.5 {
        eprintln!("error: --tau must be > 0.5 for LBM stability (got {})", args.tau);
        std::process::exit(1);
    }

    let cfg = SimulationConfig {
        nx: args.nx, ny: args.ny,
        tau: args.tau, u_in: args.velocity,
        steps: args.steps, save_every: args.save_every,
        output_dir: args.out.clone(),
        rho0: 1.0,
    };

    let nu = (cfg.tau - 0.5) / 3.0;
    let mode = if args.workers > 1 { format!("parallel  |  workers {}", args.workers) }
               else                { "sequential".to_string() };
    println!(
        "NACA {}  |  AoA {}°  |  tau {}  u_in {}  |  Re ≈ {:.0}  |  {} steps  |  {}",
        args.naca.to_uppercase(), args.angle, cfg.tau, cfg.u_in,
        cfg.u_in * args.chord as f64 / nu, cfg.steps, mode,
    );

    let obstacle = build_obstacle(&args.naca, cfg.nx, cfg.ny, args.angle, args.chord);
    let mut buf = SnapshotBuffer::new(cfg.nx, cfg.ny, cfg.steps, cfg.save_every, args.full_precision);

    if args.workers > 1 {
        run_parallel(&cfg, obstacle, &mut buf, args.workers);
    } else {
        run(&cfg, obstacle, &mut buf);
    }
}
