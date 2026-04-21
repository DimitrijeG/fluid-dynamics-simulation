import os
import numpy as np


class SnapshotBuffer:
    """
    Accumulates macroscopic snapshots in memory during the simulation run,
    then flushes them all to disk in one batch at the end.

    Each entry stores (step_num, ux, uy, rho).
    The obstacle mask is identical every step so it is stored once and
    injected at flush time.
    """

    def __init__(self, nx: int, ny: int, steps: int, save_every: int):
        self._buf: list = []
        self._bytes_per_snap = nx * ny * 8 * 3          # ux + uy + rho, float64
        self._est_total_mb   = (steps // save_every + 1) * self._bytes_per_snap / 1e6

    def add(self, step_num: int, ux: np.ndarray, uy: np.ndarray, rho: np.ndarray) -> None:
        self._buf.append((step_num, ux, uy, rho))

    def size_mb(self) -> float:
        return len(self._buf) * self._bytes_per_snap / 1e6

    def report(self, current_step: int, total_steps: int) -> None:
        print(f"step {current_step:6d} / {total_steps}"
              f"  |  buffer {self.size_mb():.1f} MB"
              f" / ~{self._est_total_mb:.0f} MB estimated total")

    def flush(self, obstacle: np.ndarray, output_dir: str) -> None:
        print(f"  flushing {len(self._buf)} snapshots to disk …")
        os.makedirs(output_dir, exist_ok=True)
        for step_num, ux, uy, rho in self._buf:
            np.savez(
                os.path.join(output_dir, f"step_{step_num:06d}.npz"),
                ux=ux, uy=uy, rho=rho, obstacle=obstacle,
            )
        self._buf.clear()
