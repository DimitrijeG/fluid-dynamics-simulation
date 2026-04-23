// Binary snapshot format - language-agnostic flat binary.
//
// Header (40 bytes, all little-endian):
//   [0..4]   magic "FLBD"
//   [4..8]   format version u32 = 1
//   [8..16]  step number u64
//   [16..24] nx u64
//   [24..32] ny u64
//   [32..40] flags u64  (bit 0 = 1 → f64 full precision; 0 → f32)
//
// Data (row-major, little-endian):
//   ux       nx*ny × f32 (or f64 if full-precision)
//   uy       nx*ny × f32 (or f64 if full-precision)
//   rho      nx*ny × f32 (or f64 if full-precision)
//   obstacle nx*ny × u8 (0 or 1)

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"FLBD";
const VERSION: u32 = 1;
const HEADER_SIZE: usize = 40;

pub struct SnapshotBuffer {
    entries: Vec<(usize, Vec<f64>, Vec<f64>, Vec<f64>)>,
    nx: usize,
    ny: usize,
    bytes_per_snap: usize,
    est_total_mb: f64,
    full_precision: bool,
}

impl SnapshotBuffer {
    pub fn new(nx: usize, ny: usize, steps: usize, save_every: usize, full_precision: bool) -> Self {
        let floats_bytes = if full_precision { 8 } else { 4 };
        let bytes_per_snap = HEADER_SIZE + nx * ny * (3 * floats_bytes + 1);
        let est_total_mb = ((steps - 1) / save_every + 2) as f64 * bytes_per_snap as f64 / 1e6;
        SnapshotBuffer { entries: Vec::new(), nx, ny, bytes_per_snap, est_total_mb, full_precision }
    }

    pub fn add(&mut self, step: usize, ux: &[f64], uy: &[f64], rho: &[f64]) {
        self.entries.push((step, ux.to_vec(), uy.to_vec(), rho.to_vec()));
    }

    pub fn size_mb(&self) -> f64 {
        self.entries.len() as f64 * self.bytes_per_snap as f64 / 1e6
    }

    pub fn report(&self, current: usize, total: usize) {
        println!(
            "step {:6} / {}  |  buffer {:.1} MB / ~{:.0} MB estimated total",
            current, total, self.size_mb(), self.est_total_mb,
        );
    }

    pub fn flush(&mut self, obstacle: &[bool], output_dir: &str) -> io::Result<()> {
        fs::create_dir_all(output_dir)?;
        let abs_dir = fs::canonicalize(output_dir)
            .unwrap_or_else(|_| std::path::PathBuf::from(output_dir));
        // canonicalize on Windows returns \\?\ UNC prefix — strip it for display
        let abs_dir_str = abs_dir.to_string_lossy();
        let abs_dir_display = abs_dir_str.strip_prefix(r"\\?\").unwrap_or(&abs_dir_str);
        println!("  flushing {} snapshots to {}", self.entries.len(), abs_dir_display);
        let nx = self.nx;
        let ny = self.ny;
        let fp = self.full_precision;

        for (step, ux, uy, rho) in &self.entries {
            let path = Path::new(output_dir).join(format!("step_{:06}.bin", step));
            write_snapshot(&path, *step, nx, ny, ux, uy, rho, obstacle, fp)?;
        }
        self.entries.clear();
        Ok(())
    }
}

fn write_snapshot(
    path: &Path,
    step: usize,
    nx: usize,
    ny: usize,
    ux: &[f64],
    uy: &[f64],
    rho: &[f64],
    obstacle: &[bool],
    full_precision: bool,
) -> io::Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    let flags: u64 = if full_precision { 1 } else { 0 };
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&(step as u64).to_le_bytes())?;
    w.write_all(&(nx as u64).to_le_bytes())?;
    w.write_all(&(ny as u64).to_le_bytes())?;
    w.write_all(&flags.to_le_bytes())?;

    if full_precision {
        for &v in ux  { w.write_all(&v.to_le_bytes())?; }
        for &v in uy  { w.write_all(&v.to_le_bytes())?; }
        for &v in rho { w.write_all(&v.to_le_bytes())?; }
    } else {
        for &v in ux  { w.write_all(&(v as f32).to_le_bytes())?; }
        for &v in uy  { w.write_all(&(v as f32).to_le_bytes())?; }
        for &v in rho { w.write_all(&(v as f32).to_le_bytes())?; }
    }
    for &b in obstacle { w.write_all(&[b as u8])?; }

    Ok(())
}

/// Return (step, nx, ny, ux, uy, rho, obstacle). Auto-detects f32/f64 from flags.
pub fn read_snapshot(path: &Path) -> io::Result<(usize, usize, usize, Vec<f64>, Vec<f64>, Vec<f64>, Vec<bool>)> {
    let mut f = File::open(path)?;
    let mut header = [0u8; HEADER_SIZE];
    f.read_exact(&mut header)?;

    if &header[0..4] != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad magic"));
    }
    let step  = u64::from_le_bytes(header[8..16].try_into().unwrap()) as usize;
    let nx    = u64::from_le_bytes(header[16..24].try_into().unwrap()) as usize;
    let ny    = u64::from_le_bytes(header[24..32].try_into().unwrap()) as usize;
    let flags = u64::from_le_bytes(header[32..40].try_into().unwrap());
    let full_precision = flags & 1 != 0;
    let n = nx * ny;

    let read_floats = |f: &mut File, count: usize| -> io::Result<Vec<f64>> {
        if full_precision {
            let mut buf = vec![0u8; count * 8];
            f.read_exact(&mut buf)?;
            Ok(buf.chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect())
        } else {
            let mut buf = vec![0u8; count * 4];
            f.read_exact(&mut buf)?;
            Ok(buf.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
                .collect())
        }
    };

    let ux  = read_floats(&mut f, n)?;
    let uy  = read_floats(&mut f, n)?;
    let rho = read_floats(&mut f, n)?;

    let mut obs_bytes = vec![0u8; n];
    f.read_exact(&mut obs_bytes)?;
    let obstacle: Vec<bool> = obs_bytes.iter().map(|&b| b != 0).collect();

    Ok((step, nx, ny, ux, uy, rho, obstacle))
}
