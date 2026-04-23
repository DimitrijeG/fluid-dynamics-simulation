import os
import struct
from pathlib import Path

import numpy as np

# Binary format - language-agnostic flat binary.
#
# Header (40 bytes, all little-endian):
#   [0..4]   magic "FLBD"
#   [4..8]   format version u32 = 1
#   [8..16]  step number u64
#   [16..24] nx u64
#   [24..32] ny u64
#   [32..40] flags u64  (bit 0 = 1 → f64 full precision; 0 → f32)
#
# Data (row-major, little-endian):
#   ux       nx*ny × f32 (or f64 if full-precision)
#   uy       nx*ny × f32 (or f64 if full-precision)
#   rho      nx*ny × f32 (or f64 if full-precision)
#   obstacle nx*ny × u8 (0 or 1)

MAGIC = b"FLBD"
_HEADER_FMT = "<4sIQQQQ"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)  # 40 bytes


def write_snapshot(
    path: str | Path,
    step: int,
    nx: int,
    ny: int,
    ux: np.ndarray,
    uy: np.ndarray,
    rho: np.ndarray,
    obstacle: np.ndarray,
    full_precision: bool = False,
) -> None:
    flags = 1 if full_precision else 0
    dtype = "<f8" if full_precision else "<f4"
    with open(path, "wb") as f:
        f.write(struct.pack(_HEADER_FMT, MAGIC, 1, step, nx, ny, flags))
        ux.astype(dtype).tofile(f)
        uy.astype(dtype).tofile(f)
        rho.astype(dtype).tofile(f)
        obstacle.astype(np.uint8).tofile(f)


def read_snapshot(path: str | Path) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (step, nx, ny, ux, uy, rho, obstacle). Auto-detects f32/f64 from flags."""
    with open(path, "rb") as f:
        magic, _ver, step, nx, ny, flags = struct.unpack(_HEADER_FMT, f.read(_HEADER_SIZE))
        if magic != MAGIC:
            raise ValueError(f"bad magic in {path!r}: {magic!r}")
        full_precision = bool(flags & 1)
        dtype = "<f8" if full_precision else "<f4"
        itemsize = 8 if full_precision else 4
        n = nx * ny
        ux       = np.frombuffer(f.read(n * itemsize), dtype=dtype).reshape(nx, ny).astype("<f8").copy()
        uy       = np.frombuffer(f.read(n * itemsize), dtype=dtype).reshape(nx, ny).astype("<f8").copy()
        rho      = np.frombuffer(f.read(n * itemsize), dtype=dtype).reshape(nx, ny).astype("<f8").copy()
        obstacle = np.frombuffer(f.read(n),            dtype=np.uint8).reshape(nx, ny).astype(bool).copy()
    return step, nx, ny, ux, uy, rho, obstacle


class SnapshotBuffer:
    """Accumulates macroscopic snapshots in memory, flushes to .bin files at the end."""

    def __init__(self, nx: int, ny: int, steps: int, save_every: int, full_precision: bool = False):
        self._buf: list = []
        self._full_precision = full_precision
        floats_bytes = 8 if full_precision else 4
        self._bytes_per_snap = _HEADER_SIZE + nx * ny * (3 * floats_bytes + 1)
        self._est_total_mb   = ((steps - 1) // save_every + 2) * self._bytes_per_snap / 1e6

    def add(self, step_num: int, ux: np.ndarray, uy: np.ndarray, rho: np.ndarray) -> None:
        self._buf.append((step_num, ux, uy, rho))

    def size_mb(self) -> float:
        return len(self._buf) * self._bytes_per_snap / 1e6

    def report(self, current_step: int, total_steps: int) -> None:
        print(f"step {current_step:6d} / {total_steps}"
              f"  |  buffer {self.size_mb():.1f} MB"
              f" / ~{self._est_total_mb:.0f} MB estimated total")

    def flush(self, obstacle: np.ndarray, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        abs_dir = Path(output_dir).resolve()
        print(f"  flushing {len(self._buf)} snapshots to {abs_dir}")
        nx, ny = obstacle.shape
        for step_num, ux, uy, rho in self._buf:
            path = Path(output_dir) / f"step_{step_num:06d}.bin"
            write_snapshot(path, step_num, nx, ny, ux, uy, rho, obstacle, self._full_precision)
        self._buf.clear()
