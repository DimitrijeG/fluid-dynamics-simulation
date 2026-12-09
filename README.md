
# Airflow simulation around a 2D airfoil using an LBM solver

The focus of this project is on simulating airflow dynamics around a 2D airfoil in a grid space. The problem belongs to the domain of Computational Fluid Dynamics (CFD), where the Lattice Boltzmann Method (LBM) can be used as an efficient numerical approach for simulating fluid flow.

The project explores sequential and parallel implementations in Python and Rust, with a focus on parallelization strategies and performance evaluation.

![Airflow simulation](img/airflow.png)

*Velocity magnitude (top) and vorticity (bottom).*

## Theory

The Lattice Boltzmann Method is a numerical approach for fluid simulation based on discrete particle distribution functions on a lattice. It is well-suited for parallelization since computations for individual grid cells can be performed independently during appropriate algorithm phases.

## Algorithm

The simulation runs on a 2D grid using the **D2Q9 model**. Each grid cell stores 9 particle distribution functions corresponding to discrete velocity directions.

Each iteration consists of:

- **Collision step**: BGK relaxation of distributions toward local equilibrium.
- **Streaming step**: propagating distributions to neighbouring cells.
- **Boundary conditions**: enforcing flow conditions at all four domain edges and on the airfoil surface.

### Boundary conditions

| Boundary | Type | Description |
| --- | --- | --- |
| Left (x = 0) | Fixed equilibrium inflow | Uniform velocity `u_in` and density `rho0` enforced every step |
| Right (x = nx-1) | Zero-gradient outflow | Distributions copied from the adjacent inner column |
| Top / Bottom | Zero-gradient outflow | Distributions copied from the adjacent inner row |
| Airfoil surface | Bounce-back | Distributions reflected to simulate a no-slip solid wall |

The airfoil is represented as a boolean obstacle mask generated from NACA 4-digit series geometry. Macroscopic quantities (density and velocity) are derived from the distribution functions each step.

## Implementation

Both languages implement sequential and parallel solvers using a common simulation snapshot format.

### Python (`fluid-dynamics-py`)

- **Sequential**: NumPy-vectorized LBM in `src/fluid_dynamics/lbm.py`.
- **Parallel**: x-slab domain decomposition using multiprocessing and shared memory in `src/fluid_dynamics/lbm_parallel.py`.
- **Geometry**: NACA 4-digit airfoil generation with ray-casting point-in-polygon in `src/fluid_dynamics/geometry.py`.
- **Output**: binary snapshots via `src/fluid_dynamics/snapshot.py`.
- **Visualization**: interactive playback and animation export using OpenCV, Matplotlib and ImageIO.

### Rust (`fluid-dynamics-rs`)

- **Sequential**: `src/lbm.rs`, using a flat `Vec<f64>` memory layout.
- **Parallel**: `src/lbm_parallel.rs`, using Rayon for parallel computation across simulation phases.
- **Geometry**: NACA 4-digit airfoil generation with ray-casting in `src/geometry.rs`.
- **Output**: binary snapshots via `src/snapshot.rs`.
- **Visualization**: native interactive playback using minifb, with parallel frame rendering.

## Running the simulation

### Python

Requires Python 3.14 or newer and [uv](https://docs.astral.sh/uv/).

```bash
cd fluid-dynamics-py
uv sync
```

Sequential simulation:

```bash
uv run simulate --naca 2412 --angle 12
```

Parallel simulation:

```bash
uv run simulate --naca 2412 --angle 12 --workers 8
```

Interactive visualization:

```bash
uv run visualize
```

Export an animation:

```bash
uv run visualize --animate --output airflow.mp4
```

### Rust

Requires a Rust toolchain supporting the 2024 edition.

```bash
cd fluid-dynamics-rs
```

Sequential simulation:

```bash
cargo run --release --bin simulate -- --naca 2412 --angle 12
```

Parallel simulation:

```bash
cargo run --release --bin simulate -- --naca 2412 --angle 12 --workers 8
```

Interactive visualization:

```bash
cargo run --release --bin visualize
```

Export an animation (requires FFmpeg):

```bash
cargo run --release --bin visualize -- --animate --output airflow.mp4
```

### Visualization controls

| Key | Action |
| --- | --- |
| Space | Pause or resume playback |
| A / Left arrow | Previous frame |
| D / Right arrow | Next frame |
| Q / Esc | Exit |

The visualization consists of two panels:

- **Velocity magnitude**: shows the distribution of flow speed around the airfoil and its wake.
- **Vorticity**: shows local fluid rotation and the development of vortices.

### Simulation parameters

The following arguments are supported by both implementations.

| Argument | Default | Description |
| --- | --- | --- |
| `--naca` | `2412` | NACA preset: 0012, 0015, 2412, 2415, 4412, 6409 |
| `--angle` | `12.0` | Angle of attack in degrees |
| `--chord` | `160` | Chord length in lattice cells |
| `--tau` | `0.53` | Relaxation time |
| `--velocity` | `0.15` | Inlet velocity in lattice units |
| `--nx` | `400` | Grid width |
| `--ny` | `100` | Grid height |
| `--steps` | `2500` | Number of simulation steps |
| `--workers` | `1` | Number of worker processes or threads |
| `--save-every` | | Snapshot recording interval |
| `--out` | `../simulations/latest` | Snapshot output directory |
| `--full-precision` | Disabled | Store snapshots using double precision |

For longer simulations, increasing `--save-every` reduces memory consumption and snapshot storage requirements.

Example:

```bash
uv run simulate --naca 2412 --angle 12 --steps 8000 --save-every 20 --workers 8 --out ../simulations/demo
uv run visualize --simulation demo --fps 60
```

## Snapshot format

Simulation state is saved using a custom language-independent binary format (`.bin`). Both implementations can read and write the same format, allowing simulations generated in one language to be visualized using the other.

### Header (40 bytes, little-endian)

| Field | Size | Type |
| --- | --- | --- |
| Magic `FLBD` | 4 B | `u8[4]` |
| Format version (= 1) | 4 B | `u32` |
| Step number | 8 B | `u64` |
| Grid width `nx` | 8 B | `u64` |
| Grid height `ny` | 8 B | `u64` |
| Flags (bit 0 = full precision) | 8 B | `u64` |

### Data

Data immediately follows the header and is stored in row-major order.

| Field | Type | Description |
| --- | --- | --- |
| `ux` | `f32` / `f64` | x-velocity |
| `uy` | `f32` / `f64` | y-velocity |
| `rho` | `f32` / `f64` | Density |
| `obstacle` | `u8` | Solid mask (0 = fluid, 1 = solid) |

Each field contains `nx * ny` elements.

By default, velocities and density are stored as single-precision floating-point values. The `--full-precision` flag enables double precision, which is automatically detected by snapshot readers.

Files are named `step_{N:06d}.bin` and written to the simulation output directory.

## Experiments and evaluation

The performance evaluation focuses on comparing sequential and parallel computation in Python and Rust.

The benchmarking tools measure execution time and the sequential fraction of the parallel implementation.

Each benchmark performs 30 repetitions and reports:

- Mean execution time.
- Standard deviation.
- Average sequential fraction.
- Outliers detected using the interquartile range method.

Warm-up iterations are excluded from the measured execution time.

### Running benchmarks

Python:

```bash
uv run benchmark --workers 8 --steps 200 --warmup 10
```

Rust:

```bash
cargo run --release --bin benchmark -- --workers 8 --steps 200 --warmup 10
```

### Scaling experiments

- **Strong scaling**: fixed grid dimensions with varying worker counts to evaluate speedup.
- **Weak scaling**: increasing grid dimensions proportionally to the worker count to evaluate parallel efficiency.

The experimental methodology considers:

- Sequential versus parallel execution within each language.
- Python versus Rust implementations.
- Parallelization overhead and synchronization costs.
- Comparison with theoretical performance limits described by Amdahl's and Gustafson's laws.

## Academic context

Developed as part of the Advanced Programming Techniques (Napredne tehnike programiranja) course at the Faculty of Technical Sciences, University of Novi Sad.

The project focuses on applying high-performance computing concepts to a computationally intensive numerical simulation.
