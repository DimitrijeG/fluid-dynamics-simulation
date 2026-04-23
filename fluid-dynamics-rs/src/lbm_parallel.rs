use rayon::prelude::*;
use rayon::ThreadPool;

use crate::lbm::{init_state, LBMState, SimulationConfig, CX, CY, OPP, W};

pub struct ParallelLBM {
    pub state: LBMState,
    cfg: SimulationConfig,
    pool: ThreadPool,
    // Pre-allocated scratch — avoids per-step heap allocation.
    rho: Vec<f64>,
    ux: Vec<f64>,
    uy: Vec<f64>,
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
            ux: vec![0.0f64; n],
            uy: vec![0.0f64; n],
        }
    }

    /// Advance one time step. Returns (rho, ux, uy) slices into pre-allocated scratch.
    pub fn step(&mut self) -> (&[f64], &[f64], &[f64]) {
        parallel_step(
            &mut self.state,
            &self.cfg,
            &self.pool,
            &mut self.rho,
            &mut self.ux,
            &mut self.uy,
        );
        (&self.rho, &self.ux, &self.uy)
    }
}

// Free function so `state`, `cfg`, `pool`, and scratch buffers can be borrowed independently.
fn parallel_step(
    state: &mut LBMState,
    cfg: &SimulationConfig,
    pool: &ThreadPool,
    rho: &mut Vec<f64>,
    ux: &mut Vec<f64>,
    uy: &mut Vec<f64>,
) {
    let nx = state.nx;
    let ny = state.ny;
    let n = nx * ny;
    let tau = cfg.tau;

    // ── fused macroscopic + equilibrium + collision ───────────────────────────
    // All three phases are purely cell-local (no inter-cell reads), so they
    // collapse into a single parallel pass with no intermediate allocations.
    // Streaming is the first phase that reads neighbouring cells, so it must
    // run after this barrier completes across all cells.
    {
        let f = &state.f;
        let obstacle = &state.obstacle;
        let f_post = &mut state.f_post;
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
                        *r = 0.0;
                        *vx_out = 0.0;
                        *vy_out = 0.0;
                    } else {
                        // macroscopic
                        let mut rv = 0.0f64;
                        let mut mx = 0.0f64;
                        let mut my = 0.0f64;
                        for q in 0..9usize {
                            rv += fc[q];
                            mx += fc[q] * CX[q] as f64;
                            my += fc[q] * CY[q] as f64;
                        }
                        let safe = if rv > 0.0 { rv } else { 1.0 };
                        let mut vx = mx / safe;
                        let mut vy = my / safe;
                        *r = rv;
                        *vx_out = vx;
                        *vy_out = vy;

                        // clamp speed to weakly-compressible regime
                        let spd = (vx * vx + vy * vy).sqrt();
                        if spd > 0.4 {
                            let scale = 0.4 / spd.max(1e-12);
                            vx *= scale;
                            vy *= scale;
                        }

                        // equilibrium + BGK collision inline — no feq Vec needed
                        let usq = vx * vx + vy * vy;
                        for q in 0..9usize {
                            let cu = vx * CX[q] as f64 + vy * CY[q] as f64;
                            let fq = W[q] * rv * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq);
                            fp[q] = fc[q] - (fc[q] - fq) / tau;
                        }
                    }
                });
        });
    }

    // ── streaming ────────────────────────────────────────────────────────────
    // Parallelize over x: each chunk writes only to f_next[x*ny*9..(x+1)*ny*9]
    // while reading freely from f_post (shared immutable reference).
    {
        let f_post = &state.f_post;
        let f_next = &mut state.f_next;
        pool.install(|| {
            f_next
                .par_chunks_mut(ny * 9)
                .enumerate()
                .for_each(|(x, chunk)| {
                    for q in 0..9usize {
                        let cx = CX[q] as i64;
                        let cy = CY[q] as i64;
                        let sx = (x as i64 - cx).rem_euclid(nx as i64) as usize;
                        for y in 0..ny {
                            let sy = (y as i64 - cy).rem_euclid(ny as i64) as usize;
                            chunk[y * 9 + q] = f_post[(sx * ny + sy) * 9 + q];
                        }
                    }
                });
        });
    }

    // ── bounce-back + solid zeroing ───────────────────────────────────────────
    // bounce_masks is flat [q * n + xy]; q and OPP[q] are always distinct for
    // q in 1..9, so writes within a cell never conflict with streaming writes.
    {
        let f_post = &state.f_post;
        let bounce_masks = &state.bounce_masks;
        let obstacle = &state.obstacle;
        let f_next = &mut state.f_next;
        pool.install(|| {
            f_next
                .par_chunks_mut(9)
                .zip(f_post.par_chunks(9))
                .zip(obstacle.par_iter())
                .enumerate()
                .for_each(|(xy, ((fn_chunk, fp_chunk), &obs))| {
                    if obs {
                        fn_chunk.fill(0.0);
                    } else {
                        for q in 1..9usize {
                            if bounce_masks[q * n + xy] {
                                fn_chunk[OPP[q]] = fp_chunk[q];
                            }
                        }
                    }
                });
        });
    }

    // ── top/bottom zero-gradient (parallel over x) ───────────────────────────
    {
        let f_next = &mut state.f_next;
        pool.install(|| {
            f_next.par_chunks_mut(ny * 9).for_each(|chunk| {
                chunk.copy_within(9..18, 0);
                chunk.copy_within((ny - 2) * 9..(ny - 1) * 9, (ny - 1) * 9);
            });
        });
    }

    // ── left/right BCs (single columns — sequential) ─────────────────────────
    let inlet_feq = &state.inlet_feq;
    let obstacle = &state.obstacle;
    let f_next = &mut state.f_next;

    // inlet x = 0: fixed equilibrium inflow
    for y in 0..ny {
        if obstacle[y] {
            f_next[y * 9..y * 9 + 9].fill(0.0);
        } else {
            f_next[y * 9..y * 9 + 9].copy_from_slice(&inlet_feq[y * 9..y * 9 + 9]);
        }
    }

    // outlet x = nx-1: zero-gradient extrapolation
    for y in 0..ny {
        let last = (nx - 1) * ny + y;
        let prev = (nx - 2) * ny + y;
        f_next.copy_within(prev * 9..prev * 9 + 9, last * 9);
        if obstacle[last] {
            f_next[last * 9..last * 9 + 9].fill(0.0);
        }
    }

    std::mem::swap(&mut state.f, &mut state.f_next);
}
