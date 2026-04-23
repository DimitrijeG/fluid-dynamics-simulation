// NACA 4-digit airfoil geometry, matching fluid-dynamics-py/src/sim/geometry.py.

fn naca4_outline(m: f64, p: f64, t: f64, n: usize) -> Vec<[f64; 2]> {
    let x: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();

    let yt: Vec<f64> = x
        .iter()
        .map(|&xi| {
            5.0 * t
                * (0.2969 * xi.sqrt()
                    - 0.1260 * xi
                    - 0.3516 * xi.powi(2)
                    + 0.2843 * xi.powi(3)
                    - 0.1015 * xi.powi(4))
        })
        .collect();

    let (yc, dyc_dx): (Vec<f64>, Vec<f64>) = if m == 0.0 || p == 0.0 {
        (vec![0.0; n + 1], vec![0.0; n + 1])
    } else {
        let yc = x
            .iter()
            .map(|&xi| {
                if xi < p {
                    (m / p.powi(2)) * (2.0 * p * xi - xi.powi(2))
                } else {
                    (m / (1.0 - p).powi(2)) * ((1.0 - 2.0 * p) + 2.0 * p * xi - xi.powi(2))
                }
            })
            .collect();
        let dyc = x
            .iter()
            .map(|&xi| {
                if xi < p {
                    (2.0 * m / p.powi(2)) * (p - xi)
                } else {
                    (2.0 * m / (1.0 - p).powi(2)) * (p - xi)
                }
            })
            .collect();
        (yc, dyc)
    };

    let theta: Vec<f64> = dyc_dx.iter().map(|&d| d.atan()).collect();

    let mut poly: Vec<[f64; 2]> = (0..=n)
        .map(|i| {
            [
                x[i] - yt[i] * theta[i].sin(),
                yc[i] + yt[i] * theta[i].cos(),
            ]
        })
        .collect();

    let lower: Vec<[f64; 2]> = (0..=n)
        .rev()
        .map(|i| {
            [
                x[i] + yt[i] * theta[i].sin(),
                yc[i] - yt[i] * theta[i].cos(),
            ]
        })
        .collect();

    poly.extend_from_slice(&lower);
    poly
}

// Standard ray-casting point-in-polygon test.
fn point_in_polygon(px: f64, py: f64, poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

pub fn naca4_obstacle(
    nx: usize,
    ny: usize,
    m: f64,
    p: f64,
    t: f64,
    chord: usize,
    angle_deg: f64,
    cx_frac: f64,
    cy_frac: f64,
) -> Vec<bool> {
    let mut poly = naca4_outline(m, p, t, 200);

    // rotate around chord centre [0.5, 0.0]
    let ca = angle_deg.to_radians().cos();
    let sa = angle_deg.to_radians().sin();
    for pt in poly.iter_mut() {
        let dx = pt[0] - 0.5;
        let dy = pt[1];
        pt[0] = ca * dx - sa * dy + 0.5;
        pt[1] = sa * dx + ca * dy;
    }

    // scale and translate to grid
    let x0 = cx_frac * nx as f64 - 0.5 * chord as f64;
    let y0 = cy_frac * ny as f64;
    for pt in poly.iter_mut() {
        pt[0] = pt[0] * chord as f64 + x0;
        pt[1] = pt[1] * chord as f64 + y0;
    }

    let mut mask = vec![false; nx * ny];
    for x in 0..nx {
        for y in 0..ny {
            mask[x * ny + y] = point_in_polygon(x as f64, y as f64, &poly);
        }
    }

    mask
}

pub fn naca0012(nx: usize, ny: usize, angle_deg: f64, chord: usize) -> Vec<bool> {
    naca4_obstacle(nx, ny, 0.00, 0.0, 0.12, chord, angle_deg, 0.35, 0.5)
}

pub fn naca0015(nx: usize, ny: usize, angle_deg: f64, chord: usize) -> Vec<bool> {
    naca4_obstacle(nx, ny, 0.00, 0.0, 0.15, chord, angle_deg, 0.35, 0.5)
}

pub fn naca2412(nx: usize, ny: usize, angle_deg: f64, chord: usize) -> Vec<bool> {
    naca4_obstacle(nx, ny, 0.02, 0.4, 0.12, chord, angle_deg, 0.35, 0.5)
}

pub fn naca2415(nx: usize, ny: usize, angle_deg: f64, chord: usize) -> Vec<bool> {
    naca4_obstacle(nx, ny, 0.02, 0.4, 0.15, chord, angle_deg, 0.35, 0.5)
}

pub fn naca4412(nx: usize, ny: usize, angle_deg: f64, chord: usize) -> Vec<bool> {
    naca4_obstacle(nx, ny, 0.04, 0.4, 0.12, chord, angle_deg, 0.35, 0.5)
}

pub fn naca6409(nx: usize, ny: usize, angle_deg: f64, chord: usize) -> Vec<bool> {
    naca4_obstacle(nx, ny, 0.06, 0.4, 0.09, chord, angle_deg, 0.35, 0.5)
}
