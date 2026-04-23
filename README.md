# Airflow simulation around 2D airfoil using LBM solver

Target grade: 10

Focus of this project is on simulating airflow dynamics around 2D airfoil (like an airplane wing) in a grid space. This problem belongs to *Computational Fluid Dynamics* (CFD) domain so *Lattice Boltzmann Method* (LBM) can be used as an efficient numerical approach for simulating fluid flow.

## Theory

The *Lattice Boltzmann Method* is a numerical approach for fluid simulation based on discrete particle distribution functions on a lattice. It is well-suited for parallelization since computations for each grid cell can be performed independently.

## Algorithm

The simulation runs on a 2D grid using the **D2Q9 model**. Each grid cell stores 9 particle distribution functions corresponding to discrete velocity directions.

Each iteration consists of:
- **Collision step**: BGK relaxation of distributions toward local equilibrium
- **Streaming step**: propagating distributions to neighbouring cells
- **Boundary conditions**: enforcing flow at all four domain edges and on the airfoil surface

### Boundary conditions

| Boundary         | Type                     | Description                                                                  |
| ---------------- | ------------------------ | ---------------------------------------------------------------------------- |
| Left (x = 0)     | Fixed equilibrium inflow | Uniform velocity `u_in` and density `rho0` enforced every step               |
| Right (x = nx-1) | Zero-gradient outflow    | Distributions copied from the second-to-last column                          |
| Top / Bottom     | Zero-gradient outflow    | Distributions copied from the adjacent inner row - open free-stream boundary |
| Airfoil surface  | Bounce-back              | Distributions reflected back to simulate a no-slip solid wall                |

The airfoil is represented as a boolean obstacle mask generated from NACA 4-digit series geometry. Macroscopic quantities (density, velocity) are derived from the distribution functions each step.

## Implementation

Both languages implement sequential and parallel solvers with identical boundary conditions and output format.

### Python (`fluid-dynamics-py`)

- **Sequential**: numpy-vectorised LBM in `src/sim/lbm.py`
- **Parallel**: x-slab domain decomposition using `multiprocessing` + shared memory in `src/sim/lbm_parallel.py`
- **Geometry**: NACA 4-digit airfoil generation with ray-casting point-in-polygon in `src/sim/geometry.py`
- **Output**: snapshots saved as `.bin` archives via `src/sim/snapshot.py`

### Rust (`fluid-dynamics-rs`)

- **Sequential**: `src/lbm.rs` - flat `Vec<f64>` layout `[xy * 9 + q]`
- **Parallel**: `src/lbm_parallel.rs` - Rayon, parallelised over macroscopic, equilibrium, collision, streaming, and bounce-back phases
- **Geometry**: `src/geometry.rs` - NACA 4-digit outline with ray-casting, no external dependencies
- **Output**: `.bin` archives via `src/snapshot.rs`

### Running

```bash
# Python - sequential
uv run main.py --naca 2412 --angle 12

# Python - parallel
uv run main.py --naca 2412 --angle 12 --workers 8

# Rust - sequential
cargo run --release

# Rust - parallel
cargo run --release -- --workers 8
```

### Key CLI arguments (both languages)

| Argument        | Default       | Description                                |
| --------------- | ------------- | ------------------------------------------ |
| `--naca`        | `2412`        | Preset: 0012, 0015, 2412, 2415, 4412, 6409 |
| `--angle`       | `12.0`        | Angle of attack (degrees)                  |
| `--chord`       | `160`         | Chord length in lattice cells              |
| `--tau`         | `0.53`        | Relaxation time; `ν = (τ − 0.5) / 3`       |
| `--velocity`    | `0.15`        | Inlet velocity (lattice units)             |
| `--nx` / `--ny` | `400` / `100` | Grid dimensions                            |
| `--steps`       | `2500`        | Number of time steps                       |
| `--workers`     | `1`           | Process count (`1` = sequential)           |

## Snapshot Format

Simulation state is saved as a custom language-agnostic flat binary (`.bin`). Both the Python and Rust implementations read and write the same format.

### Header (40 bytes, little-endian)

| Field                          | Size | Type    |
| ------------------------------ | ---- | ------- |
| Magic `FLBD`                   | 4 B  | `u8[4]` |
| Format version (= 1)           | 4 B  | `u32`   |
| Step number                    | 8 B  | `u64`   |
| Grid width `nx`                | 8 B  | `u64`   |
| Grid height `ny`               | 8 B  | `u64`   |
| Flags (bit 1 → full precision) | 8 B  | `u64`   |

### Data (immediately after header, row-major C order)

| Field      | Size                   | Type          | Description                       |
| ---------- | ---------------------- | ------------- | --------------------------------- |
| `ux`       | `nx·ny` × 4 B (or 8 B) | `f32` / `f64` | x-velocity                        |
| `uy`       | `nx·ny` × 4 B (or 8 B) | `f32` / `f64` | y-velocity                        |
| `rho`      | `nx·ny` × 4 B (or 8 B) | `f32` / `f64` | Density                           |
| `obstacle` | `nx·ny` × 1 B          | `u8`          | Solid mask (0 = fluid, 1 = solid) |

By default velocities and density are stored as **f32** (≈ 45% smaller files). Pass `--full-precision` to both the Python and Rust runners to store as f64 instead; the flag is encoded in the `flags` header field so readers auto-detect the type.

Files are named `step_{N:06d}.bin` and written to the simulation output directory.

## Experiments and Evaluation

Performance is evaluated through scaling experiments using the Rust benchmark binary and the Python `benchmark.py` script, both producing CSV output with identical columns (`scaling, mode, workers, nx, ny, run_id, time_s`).

- **Strong scaling**: fixed grid `nx=800, ny=200`, vary worker count → measures speedup
- **Weak scaling**: base workload `400×100` per worker, `nx` grows proportionally → measures efficiency

Results compare:
- Sequential vs parallel within each language
- Python vs Rust across both modes

The analysis includes comparison with theoretical limits from *Amdahl's* and *Gustafson's* laws.
