import numpy as np
from multiprocessing import Pool
from multiprocessing.shared_memory import SharedMemory

from fluid_dynamics.lbm import CX, CY, OPP, macroscopic, equilibrium, SimulationConfig, init_state

# Per-worker globals - set once by _worker_init, read by _worker_collision/_worker_stream
_shm_f = _shm_f_post = _shm_f_next = None
_np_f  = _np_f_post  = _np_f_next  = None
_obstacle = _bounce_masks = _inlet_feq = _cfg = None
_nx = _ny = 0


# ── utilities ─────────────────────────────────────────────────────────────────

def compute_slabs(nx: int, P: int) -> list[tuple[int, int]]:
    """Split [0, nx) into P roughly-equal contiguous slabs."""
    base, extra = nx // P, nx % P
    slabs, start = [], 0
    for i in range(P):
        end = start + base + (1 if i < extra else 0)
        slabs.append((start, end))
        start = end
    return slabs


# ── worker functions (must be module-level for pickling on Windows) ───────────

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
    global _shm_f, _shm_f_post, _shm_f_next
    global _np_f, _np_f_post, _np_f_next
    global _obstacle, _bounce_masks, _inlet_feq, _cfg, _nx, _ny

    shape = (nx, ny, 9)
    _shm_f      = SharedMemory(name=shm_f_name)
    _shm_f_post = SharedMemory(name=shm_f_post_name)
    _shm_f_next = SharedMemory(name=shm_f_next_name)
    _np_f      = np.ndarray(shape, dtype=np.float64, buffer=_shm_f.buf)
    _np_f_post = np.ndarray(shape, dtype=np.float64, buffer=_shm_f_post.buf)
    _np_f_next = np.ndarray(shape, dtype=np.float64, buffer=_shm_f_next.buf)

    _obstacle = np.frombuffer(obstacle_bytes, dtype=bool).reshape(nx, ny).copy()
    _bounce_masks = [None] + [
        np.frombuffer(b, dtype=bool).reshape(nx, ny).copy()
        for b in bounce_masks_bytes
    ]
    _inlet_feq = np.frombuffer(inlet_feq_bytes, dtype=np.float64).reshape(ny, 9).copy()
    _cfg = cfg
    _nx, _ny = nx, ny


def _worker_collision(x_start: int, x_end: int) -> None:
    f_slab = _np_f[x_start:x_end]
    rho, ux, uy = macroscopic(f_slab)
    feq = equilibrium(rho, ux, uy)
    np.subtract(f_slab, (f_slab - feq) / _cfg.tau, out=_np_f_post[x_start:x_end])
    _np_f_post[x_start:x_end][_obstacle[x_start:x_end]] = 0.0


def _worker_stream(x_start: int, x_end: int, is_inlet: bool, is_outlet: bool) -> None:
    nx = _nx

    for i in range(9):
        cx, cy    = int(CX[i]), int(CY[i])
        src_start = x_start - cx
        src_end   = x_end   - cx
        if 0 <= src_start and src_end <= nx:
            strip = _np_f_post[src_start:src_end, :, i]          # contiguous - no copy
        else:
            src_x = (np.arange(x_start, x_end) - cx) % nx        # wraps at domain edge
            strip = _np_f_post[src_x, :, i]
        if cy != 0:
            strip = np.roll(strip, cy, axis=1)
        _np_f_next[x_start:x_end, :, i] = strip

    for i in range(1, 9):
        bm = _bounce_masks[i][x_start:x_end]
        _np_f_next[x_start:x_end, :, OPP[i]] = np.where(
            bm,
            _np_f_post[x_start:x_end, :, i],
            _np_f_next[x_start:x_end, :, OPP[i]],
        )

    _np_f_next[x_start:x_end][_obstacle[x_start:x_end]] = 0.0

    _np_f_next[x_start:x_end, 0,  :] = _np_f_next[x_start:x_end, 1,  :]   # bottom zero-gradient
    _np_f_next[x_start:x_end, -1, :] = _np_f_next[x_start:x_end, -2, :]  # top zero-gradient

    if is_inlet:
        _np_f_next[0, :, :] = _inlet_feq
        _np_f_next[0, _obstacle[0], :] = 0.0

    if is_outlet:
        _np_f_next[x_end - 1, :, :] = _np_f_next[x_end - 2, :, :]
        _np_f_next[x_end - 1, _obstacle[x_end - 1], :] = 0.0


# ── ParallelLBM ───────────────────────────────────────────────────────────────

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
        self._num_workers = num_workers
        self._slabs = compute_slabs(cfg.nx, num_workers)

        state = init_state(cfg, obstacle)

        shape  = (cfg.nx, cfg.ny, 9)
        nbytes = int(np.prod(shape)) * np.dtype(np.float64).itemsize

        self._shm_f      = SharedMemory(create=True, size=nbytes)
        self._shm_f_post = SharedMemory(create=True, size=nbytes)
        self._shm_f_next = SharedMemory(create=True, size=nbytes)

        self._np_f      = np.ndarray(shape, dtype=np.float64, buffer=self._shm_f.buf)
        self._np_f_post = np.ndarray(shape, dtype=np.float64, buffer=self._shm_f_post.buf)
        self._np_f_next = np.ndarray(shape, dtype=np.float64, buffer=self._shm_f_next.buf)

        np.copyto(self._np_f, state.f)

        obstacle_bytes      = obstacle.tobytes()
        bounce_masks_bytes  = [bm.tobytes() for bm in state.bounce_masks[1:]]
        inlet_feq_bytes     = state.inlet_feq.tobytes()

        self._pool = Pool(
            processes=num_workers,
            initializer=_worker_init,
            initargs=(
                self._shm_f.name,
                self._shm_f_post.name,
                self._shm_f_next.name,
                cfg.nx, cfg.ny,
                obstacle_bytes,
                bounce_masks_bytes,
                inlet_feq_bytes,
                cfg,
            ),
        )

    def step(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance one time step. Returns (rho, ux, uy) from the pre-step state."""
        rho, ux, uy = macroscopic(self._np_f)

        # Phase 1: collision - fully independent per slab
        self._pool.starmap(_worker_collision,
                           [(s, e) for s, e in self._slabs])

        # Phase 2: streaming + bounce-back + BCs
        # Workers read ghost rows directly from shared f_post (zero IPC cost).
        # The starmap barrier above guarantees phase 1 writes are complete.
        nx = self._cfg.nx
        self._pool.starmap(
            _worker_stream,
            [(s, e, s == 0, e == nx) for s, e in self._slabs],
        )

        np.copyto(self._np_f, self._np_f_next)
        return rho, ux, uy

    @property
    def f(self) -> np.ndarray:
        return self._np_f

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
