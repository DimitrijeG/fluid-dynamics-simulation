from dataclasses import dataclass
import numpy as np

CX  = np.array([ 0,  1,  0, -1,  0,  1, -1, -1,  1], dtype=np.int32)
CY  = np.array([ 0,  0,  1,  0, -1,  1,  1, -1, -1], dtype=np.int32)
W   = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
OPP = np.array([ 0,  3,  4,  1,  2,  7,  8,  5,  6], dtype=np.int32)


@dataclass
class SimulationConfig:
    nx: int
    ny: int
    tau: float    # relaxation time; nu = (tau - 0.5) / 3
    u_in: float   # inlet x-velocity (lattice units)
    steps: int
    output_dir: str
    rho0: float = 1.0
    save_every: int = 1


@dataclass
class LBMState:
    f: np.ndarray              # (nx, ny, 9) - distribution functions
    obstacle: np.ndarray       # (nx, ny)
    bounce_masks: list         # precomputed bounce-back masks
    inlet_feq: np.ndarray      # precomputed equilibrium
    f_post: np.ndarray         # reusable post-collision buffer  (nx, ny, 9)
    f_next: np.ndarray         # reusable post-streaming buffer  (nx, ny, 9)


def macroscopic(f: np.ndarray):
    rho  = f.sum(axis=2)
    safe = np.where(rho > 0.0, rho, 1.0)   # avoid divide-by-zero in solid cells
    return rho, (f * CX).sum(axis=2) / safe, (f * CY).sum(axis=2) / safe


def equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    # Replace any NaN/inf that crept in from a diverging step before clamping,
    # otherwise inf*0 = NaN propagates through the entire simulation.
    ux = np.nan_to_num(ux, nan=0.0, posinf=0.0, neginf=0.0)
    uy = np.nan_to_num(uy, nan=0.0, posinf=0.0, neginf=0.0)
    # clamp speed to keep LBM in the weakly-compressible regime and avoid overflow
    spd = np.sqrt(ux**2 + uy**2)
    scale = np.where(spd > 0.4, 0.4 / np.maximum(spd, 1e-12), 1.0)
    ux = ux * scale
    uy = uy * scale
    cu  = ux[:, :, None] * CX + uy[:, :, None] * CY
    usq = ux**2 + uy**2
    return W * rho[:, :, None] * (1.0 + 3.0*cu + 4.5*cu**2 - 1.5*usq[:, :, None])


def step(state: LBMState, cfg: SimulationConfig) -> tuple:
    f, obs = state.f, state.obstacle

    rho, ux, uy = macroscopic(f)
    feq = equilibrium(rho, ux, uy)

    # collision
    np.subtract(f, (f - feq) / cfg.tau, out=state.f_post)
    state.f_post[obs] = 0.0

    # streaming
    fp, fn = state.f_post, state.f_next
    for i in range(9):
        fn[:, :, i] = np.roll(np.roll(fp[:, :, i], CX[i], axis=0), CY[i], axis=1)

    # bounce-back
    for i in range(1, 9):
        fn[:, :, OPP[i]] = np.where(state.bounce_masks[i], fp[:, :, i], fn[:, :, OPP[i]])

    fn[obs] = 0.0
    fn[:,  0, :] = fn[:,  1, :]   # bottom zero-gradient
    fn[:, -1, :] = fn[:, -2, :]  # top zero-gradient
    fn[0,        :, :] = state.inlet_feq
    fn[0,   obs[0], :] = 0.0   # inlet
    fn[-1,       :, :] = fn[-2, :, :]
    fn[-1, obs[-1], :] = 0.0   # outlet (zero-gradient)

    state.f_next, state.f = state.f, state.f_next
    return rho, ux, uy


def init_state(cfg: SimulationConfig, obstacle: np.ndarray) -> LBMState:
    ux0 = np.full((cfg.nx, cfg.ny), cfg.u_in)
    f   = equilibrium(np.full((cfg.nx, cfg.ny), cfg.rho0), ux0, np.zeros_like(ux0))
    f[obstacle] = 0.0

    # precompute bounce-back masks (index 0 unused - rest direction never bounces)
    bounce_masks = [None]
    for i in range(1, 9):
        neighbour_solid = np.roll(np.roll(obstacle, -CX[i], axis=0), -CY[i], axis=1)
        bounce_masks.append(neighbour_solid & ~obstacle)

    # precompute inlet equilibrium row (ny,) → (1, ny) → (ny, 9) after indexing
    rho_in = np.full(cfg.ny, cfg.rho0)
    ux_in  = np.full(cfg.ny, cfg.u_in)
    inlet_feq = equilibrium(rho_in[None, :], ux_in[None, :], np.zeros((1, cfg.ny)))[0]

    return LBMState(f=f,
                    obstacle=obstacle,
                    bounce_masks=bounce_masks,
                    inlet_feq=inlet_feq,
                    f_post=np.empty_like(f),
                    f_next=np.empty_like(f))
