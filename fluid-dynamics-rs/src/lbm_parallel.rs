use std::time::Instant;

use rayon::prelude::*;
use rayon::ThreadPool;

use crate::lbm::{init_state, LBMState, SimulationConfig, CX, CY, OPP, W};
use crate::stats::PhaseStats;

pub struct ParallelLBM {
    pub state: LBMState,
    cfg: SimulationConfig,
    pool: ThreadPool,
    // Pre-allocated buffers
    rho: Vec<f64>,
    ux: Vec<f64>,
    uy: Vec<f64>,
    pub stats: PhaseStats,
}

impl ParallelLBM {
    pub fn new(cfg: SimulationConfig, obstacle: Vec<bool>, num_workers: usize) -> Self {
        let state = init_state(&cfg, obstacle);
        let n = cfg.nx * cfg.ny;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_workers)
            .build()
            .expect("failed to build Rayon thread pool");
        ParallelLBM {
            state,
            cfg,
            pool,
            rho: vec![0.0f64; n],
            ux:  vec![0.0f64; n],
            uy:  vec![0.0f64; n],
            stats: PhaseStats::default(),
        }
    }

    // Advance one time step. Returns (rho, ux, uy) slices into pre-allocated buffers
    pub fn step(&mut self) -> (&[f64], &[f64], &[f64]) {
        parallel_step(
            &mut self.state,
            &self.cfg,
            &self.pool,
            &mut self.rho,
            &mut self.ux,
            &mut self.uy,
            &mut self.stats,
        );
        (&self.rho, &self.ux, &self.uy)
    }
}

// Free function so `state`, `cfg`, `pool`, and scratch buffers can be borrowed independently
fn parallel_step(
    state: &mut LBMState,
    cfg: &SimulationConfig,
    pool: &ThreadPool,
    rho: &mut Vec<f64>,
    ux: &mut Vec<f64>,
    uy: &mut Vec<f64>,
    stats: &mut PhaseStats,
) {
    let t0 = Instant::now();
    let nx = state.nx;
    let ny = state.ny;
    let n  = nx * ny;
    let tau = cfg.tau;

    // Phase 1: macroscopic + equilibrium + collision (per cell)
    {
        let f       = &state.f;
        let obstacle = &state.obstacle;
        let f_post  = &mut state.f_post;
        pool.install(|| {
            f_post
                .par_chunks_mut(9)
                .zip(f.par_chunks(9))
                .zip(rho.par_iter_mut())
                .zip(ux.par_iter_mut())
                .zip(uy.par_iter_mut())
                .zip(obstacle.par_iter())
                .for_each(|(((((fp, fc), r), vx_out), vy_out), &obs)| {
                    if obs {
                        fp.fill(0.0);
                        *r = 0.0; *vx_out = 0.0; *vy_out = 0.0;
                        return;
                    }

                    // macroscopic
                    let (mut rv, mut mx, mut my) = (0.0f64, 0.0f64, 0.0f64);
                    for q in 0..9usize {
                        rv += fc[q];
                        mx += fc[q] * CX[q] as f64;
                        my += fc[q] * CY[q] as f64;
                    }
                    let safe = rv.max(1e-300); // avoids branch; safe for all realistic densities
                    let mut vx = mx / safe;
                    let mut vy = my / safe;
                    *r = rv; *vx_out = vx; *vy_out = vy;

                    // clamp to weakly-compressible regime (Ma < ~0.57)
                    let spd_sq = vx * vx + vy * vy;
                    if spd_sq > 0.16 {
                        let scale = 0.4 / spd_sq.sqrt();
                        vx *= scale; vy *= scale;
                    }

                    // equilibrium + BGK inline — no feq allocation needed
                    let usq = vx * vx + vy * vy;
                    for q in 0..9usize {
                        let cu = vx * CX[q] as f64 + vy * CY[q] as f64;
                        let fq = W[q] * rv * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq);
                        fp[q] = fc[q] - (fc[q] - fq) / tau;
                    }
                });
        });
    }
    stats.macro_collision_parallel += t0.elapsed();

    let t1 = Instant::now();
    // Phase 2: streaming + bounce-back (per x-column)
    {
        let f_post       = &state.f_post;
        let bounce_masks = &state.bounce_masks;
        let obstacle     = &state.obstacle;
        let f_next       = &mut state.f_next;
        pool.install(|| {
            f_next
                .par_chunks_mut(ny * 9)
                .enumerate()
                .for_each(|(x, chunk)| {
                    // streaming
                    for q in 0..9usize {
                        let cx = CX[q] as i64;
                        let cy = CY[q] as i64;
                        let sx = (x as i64 - cx).rem_euclid(nx as i64) as usize;
                        for y in 0..ny {
                            let sy = (y as i64 - cy).rem_euclid(ny as i64) as usize;
                            chunk[y * 9 + q] = f_post[(sx * ny + sy) * 9 + q];
                        }
                    }
                    // bounce-back
                    for y in 0..ny {
                        let xy = x * ny + y;
                        if obstacle[xy] {
                            chunk[y * 9..y * 9 + 9].fill(0.0);
                        } else {
                            for q in 1..9usize {
                                if bounce_masks[q * n + xy] {
                                    chunk[y * 9 + OPP[q]] = f_post[xy * 9 + q];
                                }
                            }
                        }
                    }
                });
        });
    }
    stats.stream_bounce_parallel += t1.elapsed();

    let t2 = Instant::now();
    // top / bottom zero-gradient
    for x in 0..nx {
        let base = x * ny * 9;
        state.f_next.copy_within(base + 9..base + 18, base);
        state.f_next.copy_within(base + (ny - 2) * 9..base + (ny - 1) * 9, base + (ny - 1) * 9);
    }

    // inlet / outlet BCs
    let f_next    = &mut state.f_next;
    let inlet_feq = &state.inlet_feq;
    let obstacle  = &state.obstacle;

    for y in 0..ny {
        if obstacle[y] {
            f_next[y * 9..y * 9 + 9].fill(0.0);
        } else {
            f_next[y * 9..y * 9 + 9].copy_from_slice(&inlet_feq[y * 9..y * 9 + 9]);
        }
    }

    for y in 0..ny {
        let last = (nx - 1) * ny + y;
        let prev = (nx - 2) * ny + y;
        f_next.copy_within(prev * 9..prev * 9 + 9, last * 9);
        if obstacle[last] {
            f_next[last * 9..last * 9 + 9].fill(0.0);
        }
    }
    stats.boundary_sequential += t2.elapsed();

    let t3 = Instant::now();
    std::mem::swap(&mut state.f, &mut state.f_next);
    stats.swap_sequential += t3.elapsed();
    stats.steps += 1;
}
