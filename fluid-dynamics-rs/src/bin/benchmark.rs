use std::time::Instant;

use clap::Parser;
use fluid_dynamics_rs::cli::{Args, build_config, build_obstacle};
use fluid_dynamics_rs::{lbm::SimulationConfig, lbm_parallel::ParallelLBM};

const REPEATS: usize = 30;

fn median(xs: &[f64]) -> f64 {
    let n = xs.len();
    let mid = n / 2;
    if n % 2 == 0 {
        (xs[mid - 1] + xs[mid]) / 2.0
    } else {
        xs[mid]
    }
}

fn find_iqr_outliers(xs: &[f64]) -> Vec<f64> {
    if xs.len() < 4 {
        return Vec::new();
    }

    let mut sorted = xs.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let n = sorted.len();
    let lower_half = &sorted[..n / 2];
    let upper_half = &sorted[(n + 1) / 2..];

    let q1 = median(lower_half);
    let q3 = median(upper_half);
    let iqr = q3 - q1;

    let lower_bound = q1 - 1.5 * iqr;
    let upper_bound = q3 + 1.5 * iqr;

    xs.iter()
        .copied()
        .filter(|x| *x < lower_bound || *x > upper_bound)
        .collect()
}

pub fn benchmark_parallel(
    cfg: &SimulationConfig,
    obstacle: Vec<bool>,
    num_workers: usize,
    warmup: usize,
) {
    let mut times: Vec<f64> = Vec::with_capacity(REPEATS);
    let mut seq_fractions: Vec<f64> = Vec::with_capacity(REPEATS);

    for run_idx in 0..REPEATS {
        let mut lbm = ParallelLBM::new(cfg.clone(), obstacle.clone(), num_workers);

        // Warmup - excluded from measured stats
        for _ in 0..warmup {
            lbm.step();
        }

        lbm.stats.reset();

        let t0 = Instant::now();
        for _ in 0..cfg.steps {
            lbm.step();
        }
        let wall = t0.elapsed().as_secs_f64();

        times.push(wall);
        seq_fractions.push(lbm.stats.sequential_fraction());

        println!(
            "run {:2}: {:.3}s  ({:.2} ms/step)",
            run_idx + 1,
            wall,
            wall / cfg.steps as f64 * 1000.0
        );
    }

    let mean_exec = times.iter().sum::<f64>() / REPEATS as f64;

    let std_exec = if REPEATS > 1 {
        let ss = times.iter().map(|t| (t - mean_exec).powi(2)).sum::<f64>();
        (ss / (REPEATS as f64 - 1.0)).sqrt()
    } else {
        0.0
    };

    let mean_seq_fraction = seq_fractions.iter().sum::<f64>() / REPEATS as f64;
    let outliers = find_iqr_outliers(&times);

    println!();
    println!(
        "parallel ({w}w) wall time: {mean:.3}s  ({ms:.2} ms/step)",
        w = num_workers,
        mean = mean_exec,
        ms = mean_exec / cfg.steps as f64 * 1000.0
    );
    println!("  std dev = {:.3}s", std_exec);
    println!(
        "  sequential fraction f_s = {:.4}  ({:.2}%)",
        mean_seq_fraction,
        100.0 * mean_seq_fraction
    );
    println!("  outliers: {} (values: {:?})", outliers.len(), outliers);
}

fn main() {
    let args = Args::parse();

    if args.tau <= 0.5 {
        eprintln!("error: --tau must be > 0.5 for LBM stability (got {})", args.tau);
        std::process::exit(1);
    }
    let cfg = build_config(&args);
    let nu = (cfg.tau - 0.5) / 3.0;
    let mode = if args.workers > 1 { format!("parallel  |  workers {}", args.workers) }
               else                { "sequential".to_string() };
    println!(
        "NACA {}  |  AoA {}°  |  tau {}  u_in {}  |  Re ≈ {:.0}  |  {} steps  |  {}",
        args.naca.to_uppercase(), args.angle, cfg.tau, cfg.u_in,
        cfg.u_in * args.chord as f64 / nu, cfg.steps, mode,
    );

    let obstacle = build_obstacle(&args.naca, cfg.nx, cfg.ny, args.angle, args.chord);
    benchmark_parallel(&cfg, obstacle, args.workers, args.warmup);
}
