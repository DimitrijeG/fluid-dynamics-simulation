import time
import types
import numpy as np
from multiprocessing import Pool
from multiprocessing.shared_memory import SharedMemory

from fluid_dynamics.lbm import CX, CY, OPP, macroscopic, equilibrium, SimulationConfig, init_state
from fluid_dynamics.stats import PhaseStats

# Module-level singleton holding all per-worker state.
# Must be global (not passed per-call) because worker functions must be
# module-level for pickling on Windows, so their shared-memory references
# and precomputed arrays can only be reached via module globals.
_state = types.SimpleNamespace(
    shm_f=None, shm_f_post=None, shm_f_next=None,
    f=None,     f_post=None,     f_next=None,
    obstacle=None, bounce_masks=None, inlet_feq=None,
    cfg=None, nx=0, ny=0,
    y_shift={},
)


# -- utilities -----------------------------------------------------------------

def _compute_slabs(nx: int, P: int) -> list[tuple[int, int]]:
    """Split [0, nx) into P roughly-equal contiguous slabs."""
    base, extra = nx // P, nx % P
    slabs, start = [], 0
    for i in range(P):
        end = start + base + (1 if i < extra else 0)
        slabs.append((start, end))
        start = end
    return slabs


# -- worker functions (must be module-level for pickling on Windows) -----------

def _worker_init(
    shm_f_name: str,
    shm_f_post_name: str,
    shm_f_next_name: str,
    nx: int,
    ny: int,
    obstacle_bytes: bytes,
    bounce_masks_bytes: list[bytes],
    inlet_feq_bytes: bytes,
    cfg: SimulationConfig,
) -> None:
    """Attach to shared-memory blocks and deserialise read-only arrays.
    Called once per worker process at Pool creation."""
    global _state

    shape = (nx, ny, 9)
    _state.shm_f      = SharedMemory(name=shm_f_name)
    _state.shm_f_post = SharedMemory(name=shm_f_post_name)
    _state.shm_f_next = SharedMemory(name=shm_f_next_name)
    _state.f      = np.ndarray(shape, dtype=np.float64, buffer=_state.shm_f.buf)
    _state.f_post = np.ndarray(shape, dtype=np.float64, buffer=_state.shm_f_post.buf)
    _state.f_next = np.ndarray(shape, dtype=np.float64, buffer=_state.shm_f_next.buf)

    _state.obstacle = np.frombuffer(obstacle_bytes, dtype=bool).reshape(nx, ny).copy()
    _state.bounce_masks = [None] + [
        np.frombuffer(b, dtype=bool).reshape(nx, ny).copy()
        for b in bounce_masks_bytes
    ]
    _state.inlet_feq = np.frombuffer(inlet_feq_bytes, dtype=np.float64).reshape(ny, 9).copy()
    _state.cfg = cfg
    _state.nx, _state.ny = nx, ny

    y = np.arange(ny)
    for cy in set(int(CY[i]) for i in range(9) if CY[i] != 0):
        _state.y_shift[cy] = (y - cy) % ny


def _worker_macro_collision(x_start: int, x_end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Macroscopic + BGK collision on slab [x_start, x_end).
    Fused into one pass so f is read once. Returns (rho, ux, uy) for the slab."""
    f_slab = _state.f[x_start:x_end]
    rho, ux, uy = macroscopic(f_slab)
    feq = equilibrium(rho, ux, uy)

    fp = _state.f_post[x_start:x_end]
    np.subtract(f_slab, feq, out=fp)
    fp /= _state.cfg.tau
    np.subtract(f_slab, fp, out=fp)
    fp[_state.obstacle[x_start:x_end]] = 0.0

    return rho, ux, uy


def _worker_stream(x_start: int, x_end: int, is_inlet: bool, is_outlet: bool) -> None:
    nx = _state.nx

    # -- streaming
    for i in range(9):
        cx, cy    = int(CX[i]), int(CY[i])
        src_start = x_start - cx
        src_end   = x_end   - cx
        if 0 <= src_start and src_end <= nx:
            strip = _state.f_post[src_start:src_end, :, i]   # contiguous — no copy
        else:
            src_x = (np.arange(x_start, x_end) - cx) % nx    # wraps at domain edge
            strip = _state.f_post[src_x, :, i]
        if cy != 0:
            strip = strip[:, _state.y_shift[cy]]
        _state.f_next[x_start:x_end, :, i] = strip

    # -- bounce-back
    for i in range(1, 9):
        bm = _state.bounce_masks[i][x_start:x_end]
        _state.f_next[x_start:x_end, :, OPP[i]] = np.where(
            bm,
            _state.f_post[x_start:x_end, :, i],
            _state.f_next[x_start:x_end, :, OPP[i]],
        )

    # -- solid zeroing
    _state.f_next[x_start:x_end][_state.obstacle[x_start:x_end]] = 0.0

    # -- top / bottom zero-gradient
    _state.f_next[x_start:x_end, 0,  :] = _state.f_next[x_start:x_end, 1,  :]
    _state.f_next[x_start:x_end, -1, :] = _state.f_next[x_start:x_end, -2, :]

    # -- inlet / outlet BCs (only for the boundary slabs)
    if is_inlet:
        _state.f_next[0, :, :] = _state.inlet_feq
        _state.f_next[0, _state.obstacle[0], :] = 0.0

    if is_outlet:
        _state.f_next[x_end - 1, :, :] = _state.f_next[x_end - 2, :, :]
        _state.f_next[x_end - 1, _state.obstacle[x_end - 1], :] = 0.0


# -- ParallelLBM ---------------------------------------------------------------

class ParallelLBM:
    """Parallel LBM solver using multiprocessing + shared memory.

    Domain is decomposed into x-axis slabs, one per worker.
    Collision and streaming run in parallel; ghost rows are read
    directly from shared memory without an explicit copy step.
    """

    def __init__(
        self,
        cfg: SimulationConfig,
        obstacle: np.ndarray,
        num_workers: int,
    ) -> None:
        self._cfg = cfg
        self._obstacle = obstacle
        self._slabs = _compute_slabs(cfg.nx, num_workers)

        state = init_state(cfg, obstacle)

        shape  = (cfg.nx, cfg.ny, 9)
        nbytes = int(np.prod(shape)) * np.dtype(np.float64).itemsize

        self._shm_f      = SharedMemory(create=True, size=nbytes)
        self._shm_f_post = SharedMemory(create=True, size=nbytes)
        self._shm_f_next = SharedMemory(create=True, size=nbytes)

        self._f      = np.ndarray(shape, dtype=np.float64, buffer=self._shm_f.buf)
        self._f_post = np.ndarray(shape, dtype=np.float64, buffer=self._shm_f_post.buf)
        self._f_next = np.ndarray(shape, dtype=np.float64, buffer=self._shm_f_next.buf)

        np.copyto(self._f, state.f)

        self._pool = Pool(
            processes=num_workers,
            initializer=_worker_init,
            initargs=(
                self._shm_f.name,
                self._shm_f_post.name,
                self._shm_f_next.name,
                cfg.nx, cfg.ny,
                obstacle.tobytes(),
                [bm.tobytes() for bm in state.bounce_masks[1:]],
                state.inlet_feq.tobytes(),
                cfg,
            ),
        )

        # Pre-build starmap arg tuples once — slabs never change after init
        nx = cfg.nx
        self._collision_args = [(s, e) for s, e in self._slabs]
        self._stream_args    = [(s, e, s == 0, e == nx) for s, e in self._slabs]
        self.stats           = PhaseStats()

    def step(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance one time step. Returns (rho, ux, uy) from the pre-step state."""
        t0 = time.perf_counter()

        # Phase 1: macroscopic + collision fused — workers return their slab's rho/ux/uy
        slabs_rho, slabs_ux, slabs_uy = zip(*self._pool.starmap(_worker_macro_collision, self._collision_args))
        t1 = time.perf_counter()

        rho = np.concatenate(slabs_rho)
        ux  = np.concatenate(slabs_ux)
        uy  = np.concatenate(slabs_uy)
        t2 = time.perf_counter()

        # Phase 2: streaming + bounce-back + BCs
        self._pool.starmap(_worker_stream, self._stream_args)
        t3 = time.perf_counter()

        np.copyto(self._f, self._f_next)
        t4 = time.perf_counter()

        s = self.stats
        s.collision_parallel += t1 - t0
        s.concat             += t2 - t1
        s.stream_parallel    += t3 - t2
        s.copy               += t4 - t3
        s.steps              += 1

        return rho, ux, uy

    @property
    def f(self) -> np.ndarray:
        return self._f

    def close(self) -> None:
        self._pool.terminate()
        self._pool.join()
        for shm in (self._shm_f, self._shm_f_post, self._shm_f_next):
            shm.close()
            shm.unlink()

    def __enter__(self) -> ParallelLBM:
        return self

    def __exit__(self, *_) -> None:
        self.close()
