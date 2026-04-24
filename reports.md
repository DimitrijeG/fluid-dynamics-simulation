# Experiments of strong and weak scaling using parallelization

## Hardware specification

|            | Specification                                           |
| ---------- | ------------------------------------------------------- |
| CPU        | AMD Ryzen 7 7800X3D  4.2 GHz 8 cores                    |
| CPU Cache  | L1 `512KB`, L2 `8MB`, L3 `96MB`                         |
| Memory     | 32GB DDR5 dual-channel 30CL                             |
| OS         | Windows 11 Pro                                          |
| Python     | `3.14`, numpy `2.4.4`, matplotlib `3.10.8`              |
| Rust       | `1.95.0`, clap `4.6.1`, minifb `0.27.0`, rayon `1.12.0` |
| Parameters | 30 reps per benchmark                                   |

## Code portions

Measured by benchmarking code portions with a single worker.

|        | Sequential | Parallel |
| ------ | ---------- | -------- |
| Python | 1.93%      | 98.07%   |
| Rust   | 0.13%      | 99.87%   |

## Strong scaling (Amdahl)

$$S(p) = \frac{1}{f_s + \dfrac{1 - f_s}{p}}$$

Tests are performed on a grid `800x200` with `1000` steps. Theoretical maximal speedup at ∞ cores is:
- Python `52x`
- Rust `769x`

#### Python

| Workers | Mean (s) | Std deviation (s) | Min (s) | Speedup |
| ------- | -------- | ----------------- | ------- | ------- |
| 1       | 44.53    | 0.256             | 44.26   | 1x      |
| 2       | 24.26    | 0.199             | 23.84   | 1.84x   |
| 4       | 15.09    | 0.323             | 14.35   | 2.95x   |
| 6       | 12.55    | 0.180             | 12.24   | 3.55x   |
| 8       | 12.12    | 0.128             | 11.97   | 3.67x   |

#### Rust

| Workers | Mean (s) | Std deviation (s) | Min (s) | Speedup |
| ------- | -------- | ----------------- | ------- | ------- |
| 1       | 6.671    | 0.019             | 6.643   | 1x      |
| 2       | 3.426    | 0.018             | 3.405   | 1.95x   |
| 4       | 1.747    | 0.017             | 1.741   | 3.82x   |
| 6       | 1.210    | 0.017             | 1.203   | 5.51x   |
| 8       | 0.904    | 0.019             | 0.897   | 7.38x   |

## Weak scaling (Gustafson)

$$S_G(p) = p - f_s(p - 1)$$

$$E(p) = \frac{S_G(p)}{p}$$

Tests are performed with the fixed `Ny=200` with `1000` steps. Theoretical efficiency at p → ∞ is:
- Python: 98.07%
- Rust: 99.87%

#### Python

| Workers | Nx   | Mean (s) | Std deviation (s) | Min (s) | Efficiency |
| ------- | ---- | -------- | ----------------- | ------- | ---------- |
| 1       | 200  | 11.31    | 0.168             | 11.00   | 100%       |
| 2       | 400  | 11.40    | 0.122             | 11.02   | 99%        |
| 4       | 800  | 15.09    | 0.323             | 14.35   | 75%        |
| 6       | 1200 | 20.06    | 0.197             | 19.82   | 56%        |
| 8       | 1600 | 25.74    | 0.121             | 25.54   | 44%        |

#### Rust

| Workers | Nx   | Mean (s) | Std deviation (s) | Min (s) | Efficiency |
| ------- | ---- | -------- | ----------------- | ------- | ---------- |
| 1       | 200  | 1.627    | 0.020             | 1.609   | 100%       |
| 2       | 400  | 1.718    | 0.017             | 1.701   | 95%        |
| 4       | 800  | 1.747    | 0.017             | 1.741   | 93%        |
| 6       | 1200 | 1.816    | 0.015             | 1.806   | 89%        |
| 8       | 1600 | 1.810    | 0.012             | 1.798   | 90%        |

## Summary

Python speedup and efficiency collapses because multiprocessing IPC overhead (pickling/unpickling arrays between processes) grows with grid size - at Nx=1600 it is moving 4× more data per step than at Nx=400. Rust threads share memory so they don't pay that cost.

The measured `f_s = 1.93%` for Python is correct but incomplete. The benchmark timer wraps the entire `starmap` call as "parallel time", which means IPC serialization, pipe transfer, and barrier wait (waiting for the slowest worker) are all hidden inside the parallel bucket rather than counted as sequential overhead. This is why the effective serial fraction grows with worker count (1.93% at 1 worker → ~7.8% at 8 workers) and why measured speedup falls short of Amdahl's prediction. Rust is unaffected because Rayon threads share memory — there is no serialization and the work-stealing scheduler eliminates the barrier wait.

## Visualizations

![Python strong scaling](img/python_strong_scaling.png)

![Rust strong scaling](img/rust_strong_scaling.png)

![Python weak scaling](img/python_weak_scaling.png)

![Rust weak scaling](img/rust_weak_scaling.png)
