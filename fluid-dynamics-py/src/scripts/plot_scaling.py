import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── data ──────────────────────────────────────────────────────────────────────

workers = [1, 2, 4, 6, 8]

py_strong_mean    = [44.53, 24.26, 15.09, 12.55, 12.12]
py_strong_std     = [0.256,  0.199,  0.323,  0.180,  0.128]
py_strong_speedup = [1.0, 1.84, 2.95, 3.55, 3.67]

rs_strong_mean    = [6.671, 3.426, 1.747, 1.210, 0.904]
rs_strong_std     = [0.019, 0.018, 0.017, 0.017, 0.019]
rs_strong_speedup = [1.0, 1.95, 3.82, 5.51, 7.38]

py_weak_nx         = [200, 400, 800, 1200, 1600]
py_weak_efficiency = [100, 99, 75, 56, 44]
py_weak_mean       = [11.31, 11.40, 15.09, 20.06, 25.74]
py_weak_std        = [0.168,  0.122,  0.323,  0.197,  0.121]

rs_weak_nx         = [200, 400, 800, 1200, 1600]
rs_weak_efficiency = [100, 95, 93, 89, 90]
rs_weak_mean       = [1.627, 1.718, 1.747, 1.816, 1.810]
rs_weak_std        = [0.020, 0.017, 0.017, 0.015, 0.012]

# ── Amdahl theoretical curves ─────────────────────────────────────────────────

p_fine = np.linspace(1, 8, 200)

def amdahl_speedup(fs, p):
    return 1.0 / (fs + (1 - fs) / p)

py_fs = 0.0193
rs_fs = 0.0013

# ── helpers ───────────────────────────────────────────────────────────────────

BLUE  = "#4C72B0"
GREEN = "#2CA02C"

def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.3,
        "figure.dpi":        150,
    })

# ── plot 1: Python strong scaling ─────────────────────────────────────────────

style()
fig, ax = plt.subplots(figsize=(6, 4))

ax.plot(p_fine, amdahl_speedup(py_fs, p_fine), "--", color=BLUE, alpha=0.6,
        label=f"Amdahl ($f_s$={py_fs:.2%})")
ax.errorbar(workers, py_strong_speedup, fmt="o-", color=BLUE,
            yerr=[s / py_strong_mean[0] for s in py_strong_std],
            capsize=4, label="Measured")
ax.plot(workers, workers, ":", color="gray", alpha=0.5, label="Ideal")

ax.set_title("Python — Strong Scaling (Amdahl)")
ax.set_xlabel("Workers")
ax.set_ylabel("Speedup")
ax.set_xticks(workers)
ax.legend()
fig.tight_layout()
fig.savefig("python_strong_scaling.png")
print("saved python_strong_scaling.png")

# ── plot 2: Rust strong scaling ───────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(6, 4))

ax.plot(p_fine, amdahl_speedup(rs_fs, p_fine), "--", color=GREEN, alpha=0.6,
        label=f"Amdahl ($f_s$={rs_fs:.2%})")
ax.errorbar(workers, rs_strong_speedup, fmt="o-", color=GREEN,
            yerr=[s / rs_strong_mean[0] for s in rs_strong_std],
            capsize=4, label="Measured")
ax.plot(workers, workers, ":", color="gray", alpha=0.5, label="Ideal")

ax.set_title("Rust — Strong Scaling (Amdahl)")
ax.set_xlabel("Workers")
ax.set_ylabel("Speedup")
ax.set_xticks(workers)
ax.legend()
fig.tight_layout()
fig.savefig("rust_strong_scaling.png")
print("saved rust_strong_scaling.png")

# ── plot 3: Python weak scaling ───────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(6, 4))

ax.axhline(100, linestyle="--", color="gray", alpha=0.5, label="Ideal (100%)")
ax.plot(workers, py_weak_efficiency, "o-", color=BLUE, label="Measured efficiency")

ax.set_title("Python — Weak Scaling (Gustafson)\n$N_x = 200 \\times p$,  $N_y = 200$")
ax.set_xlabel("Workers")
ax.set_ylabel("Efficiency (%)")
ax.set_ylim(0, 110)
ax.yaxis.set_major_formatter(ticker.PercentFormatter())
ax.set_xticks(workers)
ax.legend()
fig.tight_layout()
fig.savefig("python_weak_scaling.png")
print("saved python_weak_scaling.png")

# ── plot 4: Rust weak scaling ─────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(6, 4))

ax.axhline(100, linestyle="--", color="gray", alpha=0.5, label="Ideal (100%)")
ax.plot(workers, rs_weak_efficiency, "o-", color=GREEN, label="Measured efficiency")

ax.set_title("Rust — Weak Scaling (Gustafson)\n$N_x = 200 \\times p$,  $N_y = 200$")
ax.set_xlabel("Workers")
ax.set_ylabel("Efficiency (%)")
ax.set_ylim(0, 110)
ax.yaxis.set_major_formatter(ticker.PercentFormatter())
ax.set_xticks(workers)
ax.legend()
fig.tight_layout()
fig.savefig("rust_weak_scaling.png")
print("saved rust_weak_scaling.png")

plt.show()
