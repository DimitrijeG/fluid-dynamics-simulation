# Airflow simulation around 2D airfoil using LBM solver

Target grade: 10

Focus of this project is on simulating airflow dynamics around 2D airfoil (like an airplane wing) in a grid space. This problem belongs to *Computational Fluid Dynamics* (CFD) domain so *Lattice Boltzmann Method* (LBM) can be used as an efficient numerical approach for simulating fluid flow.

## Theory

The *Lattice Boltzmann Method* is a numerical approach for fluid simulation based on discrete particle distribution functions on a lattice. It is well-suited for parallelization since computations for each grid cell can be performed independently.

## Algorithm

The simulation will be performed on a 2D grid using the **D2Q9 model**. Each grid cell stores particle distribution functions corresponding to discrete velocity directions.

Each iteration of the simulation consists of:
- **collision step**: updating distributions based on local equilibrium
- **streaming step**: propagating distributions to neighboring cells
- **boundary conditions**: handling inflow/outflow and solid boundaries

The airfoil will be represented as an obstacle within the grid, using bounce-back boundary conditions to simulate fluid interaction with the surface. Macroscopic quantities such as density and velocity will be computed from the distribution functions.

## Implementation

The solution will be implemented in both Python and Rust:

- Python: sequential and parallel implementation using the multiprocessing library
- Rust: sequential and parallel implementation using threads (e.g. *Rayon*)

Simulation results will be stored in files representing system state over iterations. Visualization of results (velocity fields) will be implemented using Rust-based libraries.

As an optional extension, GPU acceleration using CUDA may be explored, either through Python (*Numba*) or integration with Rust.

## Experiments and Evaluation

Performance will be evaluated through:
- strong scaling experiments: measuring speedup with increasing number of threads for a fixed problem size
- weak scaling experiments: increasing problem size proportionally to the number of threads

The results will compare:
- sequential vs parallel implementations within each language
- Python vs Rust performance

The analysis will include comparison with theoretical speedup limits based on *Amdahl’s* and *Gustafson’s* laws.
