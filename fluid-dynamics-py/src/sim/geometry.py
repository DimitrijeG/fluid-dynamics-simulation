import numpy as np
from matplotlib.path import Path


def naca4_obstacle(nx: int, ny: int,
                   M: float, P: float, T: float,
                   chord: int  = 80,
                   angle_deg: float = 12.0,
                   cx_frac: float = 0.35,
                   cy_frac: float = 0.5) -> np.ndarray:
    """
    Boolean obstacle mask for any NACA 4-digit airfoil on an (nx, ny) grid.

    Parameters
    ----------
    M         max camber as fraction of chord  (e.g. 0.02 for 2%)
    P         chordwise position of max camber  (e.g. 0.4  for 40%)
    T         max thickness as fraction of chord (e.g. 0.12 for 12%)
    chord     chord length in grid cells
    angle_deg angle of attack in degrees
    cx_frac   horizontal centre of airfoil as fraction of nx
    cy_frac   vertical  centre of airfoil as fraction of ny
    """
    poly = _outline(M, P, T)

    ca, sa = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    rot    = np.array([[ca, -sa], [sa, ca]])
    center = np.array([0.5, 0.0])
    poly   = (poly - center) @ rot.T + center

    x0 = cx_frac * nx - 0.5 * chord
    y0 = cy_frac * ny
    poly[:, 0] = poly[:, 0] * chord + x0
    poly[:, 1] = poly[:, 1] * chord + y0

    xi, yi  = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    airfoil = Path(poly).contains_points(
        np.column_stack([xi.ravel(), yi.ravel()])
    ).reshape(nx, ny)

    walls = np.zeros((nx, ny), dtype=bool)
    walls[:, 0]  = True
    walls[:, -1] = True
    return airfoil | walls


def _outline(M: float, P: float, T: float, n: int = 200) -> np.ndarray:
    """Closed polygon outline in normalised [0, 1] coords, shape (2n+2, 2)."""
    x = np.linspace(0.0, 1.0, n + 1)

    yt = 5*T * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2
                + 0.2843*x**3    - 0.1015*x**4)

    if M == 0.0 or P == 0.0:
        yc     = np.zeros_like(x)
        dyc_dx = np.zeros_like(x)
    else:
        front  = x < P
        yc     = np.where(front,
                          (M / P**2)     * (2*P*x - x**2),
                          (M / (1-P)**2) * ((1 - 2*P) + 2*P*x - x**2))
        dyc_dx = np.where(front,
                          (2*M / P**2)     * (P - x),
                          (2*M / (1-P)**2) * (P - x))
    theta  = np.arctan(dyc_dx)

    xu = x - yt * np.sin(theta);  yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta);  yl = yc - yt * np.cos(theta)

    return np.column_stack([np.concatenate([xu, xl[::-1]]),
                            np.concatenate([yu, yl[::-1]])])


# ── presets ───────────────────────────────────────────────────────────────────

def naca0012(nx, ny, **kw): return naca4_obstacle(nx, ny, M=0.00, P=0.0, T=0.12, **kw)
def naca0015(nx, ny, **kw): return naca4_obstacle(nx, ny, M=0.00, P=0.0, T=0.15, **kw)
def naca2412(nx, ny, **kw): return naca4_obstacle(nx, ny, M=0.02, P=0.4, T=0.12, **kw)
def naca2415(nx, ny, **kw): return naca4_obstacle(nx, ny, M=0.02, P=0.4, T=0.15, **kw)
def naca4412(nx, ny, **kw): return naca4_obstacle(nx, ny, M=0.04, P=0.4, T=0.12, **kw)
def naca6409(nx, ny, **kw): return naca4_obstacle(nx, ny, M=0.06, P=0.4, T=0.09, **kw)
