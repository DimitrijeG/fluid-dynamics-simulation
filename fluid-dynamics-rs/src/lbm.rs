pub const CX: [i32; 9] = [0, 1, 0, -1, 0, 1, -1, -1, 1];
pub const CY: [i32; 9] = [0, 0, 1, 0, -1, 1, 1, -1, -1];
pub const W: [f64; 9] = [
    4.0 / 9.0,
    1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
];
pub const OPP: [usize; 9] = [0, 3, 4, 1, 2, 7, 8, 5, 6];

#[derive(Clone)]
pub struct SimulationConfig {
    pub nx: usize,
    pub ny: usize,
    pub tau: f64,
    pub u_in: f64,
    pub steps: usize,
    pub output_dir: String,
    pub rho0: f64,
    pub save_every: usize,
}

pub struct LBMState {
    pub f: Vec<f64>,                   // nx * ny * 9
    pub obstacle: Vec<bool>,           // nx * ny
    pub bounce_masks: Vec<Vec<bool>>,  // [9][nx * ny], index 0 unused (all false)
    pub inlet_feq: Vec<f64>,           // ny * 9
    pub f_post: Vec<f64>,              // nx * ny * 9
    pub f_next: Vec<f64>,              // nx * ny * 9
    pub nx: usize,
    pub ny: usize,
}

pub fn macroscopic(state: &LBMState) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = state.nx * state.ny;
    let mut rho = vec![0.0f64; n];
    let mut ux = vec![0.0f64; n];
    let mut uy = vec![0.0f64; n];
    for xy in 0..n {
        let base = xy * 9;
        let mut r = 0.0f64;
        let mut mx = 0.0f64;
        let mut my = 0.0f64;
        for q in 0..9usize {
            let fv = state.f[base + q];
            r += fv;
            mx += fv * CX[q] as f64;
            my += fv * CY[q] as f64;
        }
        let safe = if r > 0.0 { r } else { 1.0 };
        rho[xy] = r;
        ux[xy] = mx / safe;
        uy[xy] = my / safe;
    }
    (rho, ux, uy)
}

pub fn equilibrium(rho: &[f64], ux: &[f64], uy: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let n = nx * ny;
    let mut feq = vec![0.0f64; n * 9];
    for xy in 0..n {
        let r = rho[xy];
        let mut vx = ux[xy];
        let mut vy = uy[xy];
        // clamp speed to weakly-compressible regime
        let spd = (vx * vx + vy * vy).sqrt();
        if spd > 0.4 {
            let scale = 0.4 / spd.max(1e-12);
            vx *= scale;
            vy *= scale;
        }
        let usq = vx * vx + vy * vy;
        let base = xy * 9;
        for q in 0..9usize {
            let cu = vx * CX[q] as f64 + vy * CY[q] as f64;
            feq[base + q] = W[q] * r * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq);
        }
    }
    feq
}

pub fn init_state(cfg: &SimulationConfig, obstacle: Vec<bool>) -> LBMState {
    let nx = cfg.nx;
    let ny = cfg.ny;
    let n = nx * ny;

    let rho0 = vec![cfg.rho0; n];
    let ux0 = vec![cfg.u_in; n];
    let uy0 = vec![0.0f64; n];
    let mut f = equilibrium(&rho0, &ux0, &uy0, nx, ny);
    for xy in 0..n {
        if obstacle[xy] {
            f[xy * 9..xy * 9 + 9].fill(0.0);
        }
    }

    // bounce_masks[q][xy]: fluid cell whose CX/CY neighbour is solid
    let mut bounce_masks: Vec<Vec<bool>> = vec![vec![false; n]; 9];
    for q in 1..9usize {
        let cx = CX[q];
        let cy = CY[q];
        for x in 0..nx {
            for y in 0..ny {
                let xy = x * ny + y;
                if !obstacle[xy] {
                    let nb_x = (x as i64 + cx as i64).rem_euclid(nx as i64) as usize;
                    let nb_y = (y as i64 + cy as i64).rem_euclid(ny as i64) as usize;
                    bounce_masks[q][xy] = obstacle[nb_x * ny + nb_y];
                }
            }
        }
    }

    // inlet equilibrium row: shape (ny, 9) stored flat as ny * 9
    let inlet_feq = {
        let rho_in = vec![cfg.rho0; ny];
        let ux_in = vec![cfg.u_in; ny];
        let uy_in = vec![0.0f64; ny];
        equilibrium(&rho_in, &ux_in, &uy_in, 1, ny)
    };

    LBMState {
        f,
        obstacle,
        bounce_masks,
        inlet_feq,
        f_post: vec![0.0f64; n * 9],
        f_next: vec![0.0f64; n * 9],
        nx,
        ny,
    }
}

// Advances one time step. Returns (rho, ux, uy) from the pre-step state.
pub fn step(state: &mut LBMState, cfg: &SimulationConfig) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nx = state.nx;
    let ny = state.ny;
    let n = nx * ny;

    let (rho, ux, uy) = macroscopic(state);
    let feq = equilibrium(&rho, &ux, &uy, nx, ny);

    // collision: BGK update; solid cells get zeroed in the same pass
    for xy in 0..n {
        let base = xy * 9;
        if state.obstacle[xy] {
            state.f_post[base..base + 9].fill(0.0);
        } else {
            for q in 0..9 {
                state.f_post[base + q] =
                    state.f[base + q] - (state.f[base + q] - feq[base + q]) / cfg.tau;
            }
        }
    }

    // streaming: f_next[x,y,q] = f_post[(x-cx)%nx, (y-cy)%ny, q]
    for q in 0..9usize {
        let cx = CX[q];
        let cy = CY[q];
        for x in 0..nx {
            let sx = (x as i64 - cx as i64).rem_euclid(nx as i64) as usize;
            for y in 0..ny {
                let sy = (y as i64 - cy as i64).rem_euclid(ny as i64) as usize;
                state.f_next[(x * ny + y) * 9 + q] = state.f_post[(sx * ny + sy) * 9 + q];
            }
        }
    }

    // bounce-back + solid zeroing in one pass
    for xy in 0..n {
        let base = xy * 9;
        if state.obstacle[xy] {
            state.f_next[base..base + 9].fill(0.0);
        } else {
            for q in 1..9usize {
                if state.bounce_masks[q][xy] {
                    state.f_next[base + OPP[q]] = state.f_post[base + q];
                }
            }
        }
    }

    // top/bottom zero-gradient: y=0 ← y=1,  y=ny-1 ← y=ny-2
    for x in 0..nx {
        let bot = x * ny;
        let top = x * ny + ny - 1;
        state.f_next.copy_within((bot + 1) * 9..(bot + 2) * 9, bot * 9);
        state.f_next.copy_within((top - 1) * 9..top * 9, top * 9);
    }

    // inlet BC (x = 0): fixed equilibrium inflow
    for y in 0..ny {
        if state.obstacle[y] {
            state.f_next[y * 9..y * 9 + 9].fill(0.0);
        } else {
            state.f_next[y * 9..y * 9 + 9]
                .copy_from_slice(&state.inlet_feq[y * 9..y * 9 + 9]);
        }
    }

    // outlet BC (x = nx-1): zero-gradient extrapolation
    for y in 0..ny {
        let last = (nx - 1) * ny + y;
        let prev = (nx - 2) * ny + y;
        state.f_next.copy_within(prev * 9..prev * 9 + 9, last * 9);
        if state.obstacle[last] {
            state.f_next[last * 9..last * 9 + 9].fill(0.0);
        }
    }

    std::mem::swap(&mut state.f, &mut state.f_next);
    (rho, ux, uy)
}
