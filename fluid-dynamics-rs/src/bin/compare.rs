use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use clap::Parser;
use fluid_dynamics_rs::snapshot::read_snapshot;

#[derive(Parser)]
#[command(name = "compare", about = "Compare two simulation output directories snapshot-by-snapshot")]
struct Args {
    dir_a: PathBuf,
    dir_b: PathBuf,

    #[arg(long, default_value_t = 1e-5, help = "absolute tolerance for pass/fail")]
    tol: f64,

    #[arg(long, help = "print per-step results even when passing")]
    verbose: bool,
}

struct FieldStats {
    max:  f64,
    mean: f64,
    rmse: f64,
}

impl FieldStats {
    fn compute(a: &[f64], b: &[f64]) -> Self {
        let n = a.len() as f64;
        let mut max  = 0.0f64;
        let mut sum  = 0.0f64;
        let mut sum2 = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            max   = max.max(d);
            sum  += d;
            sum2 += d * d;
        }
        FieldStats { max, mean: sum / n, rmse: (sum2 / n).sqrt() }
    }
}

fn step_files(dir: &Path) -> std::io::Result<BTreeSet<u64>> {
    let mut steps = BTreeSet::new();
    for entry in std::fs::read_dir(dir)? {
        let name = entry?.file_name();
        let s = name.to_string_lossy();
        if let Some(rest) = s.strip_prefix("step_") {
            if let Some(num) = rest.strip_suffix(".bin") {
                if let Ok(n) = num.parse::<u64>() {
                    steps.insert(n);
                }
            }
        }
    }
    Ok(steps)
}

fn main() {
    let args = Args::parse();

    let steps_a = step_files(&args.dir_a).expect("failed to read dir_a");
    let steps_b = step_files(&args.dir_b).expect("failed to read dir_b");

    let only_a: Vec<_> = steps_a.difference(&steps_b).collect();
    let only_b: Vec<_> = steps_b.difference(&steps_a).collect();
    let common: Vec<_> = steps_a.intersection(&steps_b).collect();

    if !only_a.is_empty() { println!("steps only in a: {:?}", only_a); }
    if !only_b.is_empty() { println!("steps only in b: {:?}", only_b); }

    if common.is_empty() {
        eprintln!("no common steps to compare");
        std::process::exit(1);
    }

    println!("comparing {} steps  (tol {:.2e})\n", common.len(), args.tol);
    println!("{:>8}  {:>6}  {:12}  {:12}  {:12}  {:12}  {:12}  {:12}  {:12}  {:12}  {:12}",
        "step", "result",
        "ux  max", "ux  mean", "ux  rmse",
        "uy  max", "uy  mean", "uy  rmse",
        "rho max", "rho mean", "rho rmse",
    );
    println!("{}", "-".repeat(130));

    let mut any_fail     = false;
    let mut global_max   = 0.0f64;
    let mut worst_step   = 0u64;
    let mut n_fail       = 0usize;

    for &step in &common {
        let path_a = args.dir_a.join(format!("step_{:06}.bin", step));
        let path_b = args.dir_b.join(format!("step_{:06}.bin", step));

        let (_, nxa, nya, uxa, uya, rhoa, obsa) =
            read_snapshot(&path_a).unwrap_or_else(|e| panic!("reading {}: {e}", path_a.display()));
        let (_, nxb, nyb, uxb, uyb, rhob, obsb) =
            read_snapshot(&path_b).unwrap_or_else(|e| panic!("reading {}: {e}", path_b.display()));

        if nxa != nxb || nya != nyb {
            println!("{:>8}  FAIL    grid mismatch {}×{} vs {}×{}", step, nxa, nya, nxb, nyb);
            any_fail = true;
            n_fail += 1;
            continue;
        }
        if obsa != obsb {
            println!("{:>8}  FAIL    obstacle masks differ", step);
            any_fail = true;
            n_fail += 1;
            continue;
        }

        let s_ux  = FieldStats::compute(&uxa, &uxb);
        let s_uy  = FieldStats::compute(&uya, &uyb);
        let s_rho = FieldStats::compute(&rhoa, &rhob);
        let step_max = s_ux.max.max(s_uy.max).max(s_rho.max);

        if step_max > global_max { global_max = step_max; worst_step = *step; }

        let pass = step_max <= args.tol;
        if !pass { any_fail = true; n_fail += 1; }

        if !pass || args.verbose {
            println!(
                "{:>8}  {:>6}  {:12.3e}  {:12.3e}  {:12.3e}  {:12.3e}  {:12.3e}  {:12.3e}  {:12.3e}  {:12.3e}  {:12.3e}",
                step,
                if pass { "pass" } else { "FAIL" },
                s_ux.max,  s_ux.mean,  s_ux.rmse,
                s_uy.max,  s_uy.mean,  s_uy.rmse,
                s_rho.max, s_rho.mean, s_rho.rmse,
            );
        }
    }

    println!("{}", "-".repeat(130));
    println!(
        "\n{} steps compared  |  {} failed  |  global max diff {:.3e} (step {})  |  {}",
        common.len(), n_fail, global_max, worst_step,
        if any_fail { "FAIL" } else { "PASS" },
    );

    if any_fail { std::process::exit(1); }
}
