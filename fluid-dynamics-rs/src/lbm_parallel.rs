use rayon::prelude::*;
use rayon::ThreadPool;

use crate::lbm::{init_state, LBMState, SimulationConfig, CX, CY, OPP, W};

pub struct ParallelLBM {
    pub state: LBMState,
    cfg: SimulationConfig,
    pool: ThreadPool,
}

impl ParallelLBM {
    pub fn new(cfg: SimulationConfig, obstacle: Vec<bool>, num_workers: usize) -> Self {
        let state = init_state(&cfg, obstacle);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_workers)
            .build()
            .expect("failed to build Rayon thread pool");
        ParallelLBM { state, cfg, pool }
    }

    /// Advance one time step. Returns (rho, ux, uy) from the pre-step state.
    pub fn step(&mut self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        // Disjoint field borrows - borrow checker tracks these separately.
        parallel_step(&mut self.state, &self.cfg, &self.pool)
    }
}

// Free function so `state`, `cfg`, and `pool` can be borrowed independently.
fn parallel_step(
    state: &mut LBMState,
    cfg: &SimulationConfig,
    pool: &ThreadPool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nx = state.nx;
    let ny = state.ny;
    let n = nx * ny;
    let tau = cfg.tau;

    // ── macroscopic ──────────────────────────────────────────────────────────
    let mut rho = vec![0.0f64; n];
    let mut ux = vec![0.0f64; n];
    let mut uy = vec![0.0f64; n];
    pool.install(|| {
        rho.par_iter_mut()
            .zip(ux.par_iter_mut())
            .zip(uy.par_iter_mut())
            .zip(state.f.par_chunks(9))
            .for_each(|(((r, vx), vy), chunk)| {
                let mut rv = 0.0f64;
                let mut mx = 0.0f64;
                let mut my = 0.0f64;
                for q in 0..9usize {
                    rv += chunk[q];
                    mx += chunk[q] * CX[q] as f64;
                    my += chunk[q] * CY[q] as f64;
                }
                let safe = if rv > 0.0 { rv } else { 1.0 };
                *r = rv;
                *vx = mx / safe;
                *vy = my / safe;
            });
    });

    // ── equilibrium ──────────────────────────────────────────────────────────
    let mut feq = vec![0.0f64; n * 9];
    pool.install(|| {
        feq.par_chunks_mut(9)
            .zip(rho.par_iter())
            .zip(ux.par_iter())
            .zip(uy.par_iter())
            .for_each(|(((chunk, &r), &vx0), &vy0)| {
                let mut vx = vx0;
                let mut vy = vy0;
                let spd = (vx * vx + vy * vy).sqrt();
                if spd > 0.4 {
                    let scale = 0.4 / spd.max(1e-12);
                    vx *= scale;
                    vy *= scale;
                }
                let usq = vx * vx + vy * vy;
                for q in 0..9usize {
                    let cu = vx * CX[q] as f64 + vy * CY[q] as f64;
                    chunk[q] = W[q] * r * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq);
                }
            });
    });

    // ── collision: BGK update; solid cells zeroed in the same pass ────────────
    {
        let f = &state.f;
        let obstacle = &state.obstacle;
        let f_post = &mut state.f_post;
        pool.install(|| {
            f_post
                .par_chunks_mut(9)
                .zip(f.par_chunks(9))
                .zip(feq.par_chunks(9))
                .zip(obstacle.par_iter())
                .for_each(|(((fp, fc), fq), &obs)| {
                    if obs {
                        fp.fill(0.0);
                    } else {
                        for q in 0..9 {
                            fp[q] = fc[q] - (fc[q] - fq[q]) / tau;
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

    // ── bounce-back + solid zeroing in one pass ───────────────────────────────
    // q and OPP[q] are always distinct for q in 1..9, so bounce-back writes
    // never conflict with streaming writes within the same cell.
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
                            if bounce_masks[q][xy] {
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
                chunk.copy_within(9..18, 0);                        // y=0 ← y=1
                chunk.copy_within((ny - 2) * 9..(ny - 1) * 9, (ny - 1) * 9); // y=ny-1 ← y=ny-2
            });
        });
    }

    // ── left/right BCs (single columns - sequential) ─────────────────────────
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
    (rho, ux, uy)
}
