use clap::Parser;

use crate::{geometry::*, lbm::SimulationConfig};

#[derive(Parser, Debug, Clone)]
#[command(author, version, about)]
pub struct Args {
    #[arg(long, default_value = "2412")]
    pub naca: String,

    #[arg(long, default_value_t = 12.0)]
    pub angle: f64,

    #[arg(long, default_value_t = 160)]
    pub chord: usize,

    #[arg(long, default_value_t = 0.53)]
    pub tau: f64,

    #[arg(long, default_value_t = 0.15)]
    pub velocity: f64,

    #[arg(long, default_value_t = 2500)]
    pub steps: usize,

    #[arg(long, default_value_t = 1)]
    pub save_every: usize,

    #[arg(long, default_value_t = 400)]
    pub nx: usize,

    #[arg(long, default_value_t = 100)]
    pub ny: usize,

    #[arg(long, default_value = "../simulations/latest")]
    pub out: String,

    #[arg(long, default_value_t = 1)]
    pub workers: usize,

    #[arg(long, default_value_t = 10)]
    pub warmup: usize,

    #[arg(long, default_value_t = false)]
    pub full_precision: bool,
}

pub fn build_config(args: &Args) -> SimulationConfig {
    SimulationConfig {
        nx: args.nx,
        ny: args.ny,
        tau: args.tau,
        u_in: args.velocity,
        steps: args.steps,
        save_every: args.save_every,
        output_dir: args.out.clone(),
        rho0: 1.0,
    }
}

pub fn build_obstacle(naca: &str, nx: usize, ny: usize, angle: f64, chord: usize) -> Vec<bool> {
    match naca {
        "0012" => naca0012(nx, ny, angle, chord),
        "0015" => naca0015(nx, ny, angle, chord),
        "2412" => naca2412(nx, ny, angle, chord),
        "2415" => naca2415(nx, ny, angle, chord),
        "4412" => naca4412(nx, ny, angle, chord),
        "6409" => naca6409(nx, ny, angle, chord),
        _ => panic!("Unknown NACA preset: {}", naca),
    }
}