use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use clap::Parser;
use minifb::{Key, KeyRepeat, Window, WindowOptions};
use rayon::prelude::*;

use fluid_dynamics_rs::snapshot::read_snapshot;

const FRAME_W: usize = 1400;
const FRAME_H: usize = 700;
const PANEL_H: usize = FRAME_H / 2;

// Colormap control points: (t, r, g, b) all in [0, 1].
// Inferno: near-black → purple → orange → pale yellow (matplotlib inferno).
const INFERNO: &[(f32, f32, f32, f32)] = &[
    (0.000, 0.001, 0.000, 0.014),
    (0.125, 0.193, 0.058, 0.293),
    (0.250, 0.441, 0.064, 0.434),
    (0.375, 0.675, 0.099, 0.368),
    (0.500, 0.865, 0.237, 0.152),
    (0.625, 0.974, 0.416, 0.068),
    (0.750, 0.993, 0.621, 0.137),
    (0.875, 0.988, 0.832, 0.344),
    (1.000, 0.988, 1.000, 0.645),
];

// RdBu_r: dark red → white → dark blue (matplotlib RdBu reversed).
const RDBU_R: &[(f32, f32, f32, f32)] = &[
    (0.000, 0.647, 0.000, 0.149),
    (0.100, 0.843, 0.188, 0.153),
    (0.200, 0.957, 0.427, 0.263),
    (0.300, 0.992, 0.682, 0.380),
    (0.400, 0.996, 0.859, 0.565),
    (0.500, 0.969, 0.969, 0.969),
    (0.600, 0.737, 0.839, 0.996),
    (0.700, 0.392, 0.671, 0.976),
    (0.800, 0.129, 0.400, 0.875),
    (0.900, 0.059, 0.275, 0.635),
    (1.000, 0.020, 0.188, 0.380),
];

fn sample_cmap(cp: &[(f32, f32, f32, f32)], t: f32) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let i = cp.partition_point(|p| p.0 < t).saturating_sub(1).min(cp.len() - 2);
    let (t0, r0, g0, b0) = cp[i];
    let (t1, r1, g1, b1) = cp[i + 1];
    let f = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
    let r = ((r0 + f * (r1 - r0)).clamp(0.0, 1.0) * 255.0) as u32;
    let g = ((g0 + f * (g1 - g0)).clamp(0.0, 1.0) * 255.0) as u32;
    let b = ((b0 + f * (b1 - b0)).clamp(0.0, 1.0) * 255.0) as u32;
    (r << 16) | (g << 8) | b
}

struct Snap {
    #[allow(dead_code)]
    step: usize,
    nx: usize,
    ny: usize,
    speed: Vec<f32>,
    vorticity: Vec<f32>,
    obstacle: Vec<bool>,
}

fn load_snap(path: &Path) -> Snap {
    let (step, nx, ny, ux, uy, _rho, obstacle) =
        read_snapshot(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));

    let mut speed = vec![0.0f32; nx * ny];
    let mut vorticity = vec![0.0f32; nx * ny];

    for i in 0..nx * ny {
        if !obstacle[i] {
            speed[i] = (ux[i] * ux[i] + uy[i] * uy[i]).sqrt() as f32;
        }
    }

    // vorticity: ∂uy/∂x − ∂ux/∂y  (central finite differences)
    for x in 1..nx - 1 {
        for y in 1..ny - 1 {
            if obstacle[x * ny + y] {
                continue;
            }
            let duy_dx = (uy[(x + 1) * ny + y] - uy[(x - 1) * ny + y]) * 0.5;
            let dux_dy = (ux[x * ny + y + 1] - ux[x * ny + y - 1]) * 0.5;
            vorticity[x * ny + y] = (duy_dx - dux_dy) as f32;
        }
    }

    Snap { step, nx, ny, speed, vorticity, obstacle }
}

fn percentile(vals: &[f32], p: f32) -> f32 {
    let mut v: Vec<f32> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return 0.0;
    }
    v.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = ((p / 100.0 * (v.len() - 1) as f32) as usize).min(v.len() - 1);
    v[idx]
}

fn color_limits(snaps: &[Snap]) -> (f32, f32) {
    let speed_max = snaps
        .iter()
        .map(|s| percentile(&s.speed, 99.0))
        .fold(0.15f32, f32::max);
    let vlim = snaps
        .iter()
        .map(|s| {
            let abs: Vec<f32> = s.vorticity.iter().map(|v| v.abs()).collect();
            percentile(&abs, 98.0)
        })
        .fold(0.01f32, f32::max);
    (speed_max, vlim)
}

/// Render a frame into a `FRAME_W × FRAME_H` minifb buffer (0x00RRGGBB).
///
/// Top panel = speed (inferno), bottom panel = vorticity (RdBu_r).
/// Field is mapped with x→column, y→row-inverted so y=0 appears at image bottom.
fn render_frame(snap: &Snap, speed_max: f32, vlim: f32) -> Vec<u32> {
    let nx = snap.nx;
    let ny = snap.ny;
    let mut buf = vec![0u32; FRAME_W * FRAME_H];

    buf.par_chunks_mut(FRAME_W).enumerate().for_each(|(pr, row)| {
        let (field, vmin, vmax, cmap): (&[f32], f32, f32, &[(f32, f32, f32, f32)]) =
            if pr < PANEL_H {
                (&snap.speed, 0.0, speed_max, INFERNO)
            } else {
                (&snap.vorticity, -vlim, vlim, RDBU_R)
            };
        let local_pr = if pr < PANEL_H { pr } else { pr - PANEL_H };

        for px in 0..FRAME_W {
            let x = px * nx / FRAME_W;
            let y = (PANEL_H - 1 - local_pr) * ny / PANEL_H;
            let idx = x * ny + y;

            if snap.obstacle[idx] {
                // White outline on obstacle edge, dark grey fill inside.
                let is_edge = (x > 0 && !snap.obstacle[(x - 1) * ny + y])
                    || (x + 1 < nx && !snap.obstacle[(x + 1) * ny + y])
                    || (y > 0 && !snap.obstacle[x * ny + y - 1])
                    || (y + 1 < ny && !snap.obstacle[x * ny + y + 1]);
                row[px] = if is_edge { 0xFFFFFF } else { 0x888888 };
            } else {
                let t = (field[idx] - vmin) / (vmax - vmin + 1e-12);
                row[px] = sample_cmap(cmap, t);
            }
        }
    });

    buf
}

fn sorted_snapshots(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot open {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("step_") && n.ends_with(".bin"))
                .unwrap_or(false)
        })
        .collect();
    paths.sort();
    if paths.is_empty() {
        panic!("no step_*.bin snapshots found in {}", dir.display());
    }
    paths
}

fn step_num(path: &Path) -> usize {
    path.file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_prefix("step_"))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

#[derive(Parser)]
#[command(about = "Interactive LBM fluid-dynamics visualizer")]
struct Args {
    /// Simulation name (subdirectory under --dir)
    #[arg(long, default_value = "latest")]
    simulation: String,
    /// Root directory containing simulation subdirectories
    #[arg(long, default_value = "../simulations")]
    dir: PathBuf,
    /// Export to video file instead of interactive playback
    #[arg(long)]
    animate: bool,
    /// Output path for animation (default: animation.mp4)
    #[arg(long)]
    output: Option<PathBuf>,
    /// Playback / export frame rate
    #[arg(long, default_value = "30")]
    fps: u32,
}

fn play(snaps: &[Snap], step_nums: &[usize], speed_max: f32, vlim: f32, fps: u32) {
    println!("pre-rendering {} frames ...", snaps.len());
    let frames: Vec<Vec<u32>> = snaps
        .par_iter()
        .map(|s| render_frame(s, speed_max, vlim))
        .collect();

    let mut window = Window::new(
        "LBM Fluid Dynamics",
        FRAME_W,
        FRAME_H,
        WindowOptions { resize: false, ..Default::default() },
    )
    .expect("failed to create window");

    window.set_target_fps(fps as usize);

    let mut idx = 0usize;
    let mut paused = false;
    println!("controls:  Space=pause  A/D or ←/→=step  Q/Esc=quit");

    while window.is_open()
        && !window.is_key_down(Key::Q)
        && !window.is_key_down(Key::Escape)
    {
        if window.is_key_pressed(Key::Space, KeyRepeat::No) {
            paused = !paused;
        }
        if window.is_key_pressed(Key::D, KeyRepeat::Yes)
            || window.is_key_pressed(Key::Right, KeyRepeat::Yes)
        {
            idx = (idx + 1) % frames.len();
        }
        if window.is_key_pressed(Key::A, KeyRepeat::Yes)
            || window.is_key_pressed(Key::Left, KeyRepeat::Yes)
        {
            idx = (idx + frames.len() - 1) % frames.len();
        }

        let status = if paused { "PAUSED".to_string() } else { format!("{fps} fps") };
        window.set_title(&format!(
            "LBM  step {:>7}  [{}]  ({}/{})",
            step_nums[idx], status, idx + 1, frames.len()
        ));
        window
            .update_with_buffer(&frames[idx], FRAME_W, FRAME_H)
            .expect("window update failed");

        if !paused {
            idx = (idx + 1) % frames.len();
        }
    }
}

fn animate(
    snaps: &[Snap],
    _step_nums: &[usize],
    speed_max: f32,
    vlim: f32,
    fps: u32,
    output: &Path,
) {
    let mut ffmpeg = Command::new("ffmpeg")
        .args([
            "-y",
            "-f", "rawvideo",
            "-pixel_format", "rgb24",
            "-video_size", &format!("{FRAME_W}x{FRAME_H}"),
            "-framerate", &fps.to_string(),
            "-i", "pipe:0",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            output.to_str().expect("non-UTF-8 output path"),
        ])
        .stdin(Stdio::piped())
        .spawn()
        .expect("failed to spawn ffmpeg — make sure it is installed and on PATH");

    let stdin = ffmpeg.stdin.as_mut().unwrap();

    println!("rendering {} frames → {}", snaps.len(), output.display());
    for (i, snap) in snaps.iter().enumerate() {
        let frame = render_frame(snap, speed_max, vlim);
        // Convert 0x00RRGGBB → packed RGB24 bytes.
        let rgb: Vec<u8> = frame
            .iter()
            .flat_map(|&px| [(px >> 16) as u8, (px >> 8) as u8, px as u8])
            .collect();
        stdin.write_all(&rgb).expect("write to ffmpeg pipe failed");
        if i % 100 == 0 {
            println!("  {i}/{}", snaps.len());
        }
    }
    drop(ffmpeg.stdin.take());

    let status = ffmpeg.wait().expect("ffmpeg did not finish");
    if !status.success() {
        eprintln!("ffmpeg exited with {status}");
    } else {
        println!("saved → {}", output.display());
    }
}

fn main() {
    let args = Args::parse();
    let sim_dir = args.dir.join(&args.simulation);

    let paths = sorted_snapshots(&sim_dir);
    let step_nums: Vec<usize> = paths.iter().map(|p| step_num(p)).collect();

    println!("loading {} snapshots ...", paths.len());
    let snaps: Vec<Snap> = paths.par_iter().map(|p| load_snap(p)).collect();

    let (speed_max, vlim) = color_limits(&snaps);

    if args.animate {
        let output = args.output.unwrap_or_else(|| PathBuf::from("animation.mp4"));
        animate(&snaps, &step_nums, speed_max, vlim, args.fps, &output);
    } else {
        play(&snaps, &step_nums, speed_max, vlim, args.fps);
    }
}
