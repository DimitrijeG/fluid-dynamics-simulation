import argparse
import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import imageio

from fluid_dynamics import read_snapshot

OUTPUT_DIR  = "../simulations/"
CMAP_SPEED  = plt.get_cmap("inferno")
CMAP_VORTEX = plt.get_cmap("RdBu_r")


def load_snapshot(path: str) -> dict:
    _step, _nx, _ny, ux, uy, _rho, obstacle = read_snapshot(path)
    speed     = np.sqrt(ux**2 + uy**2)
    vorticity = np.gradient(uy, axis=0) - np.gradient(ux, axis=1)
    speed[obstacle]     = 0.0
    vorticity[obstacle] = 0.0
    return dict(speed=speed, vorticity=vorticity, obstacle=obstacle)


def sorted_snapshots(directory: str) -> list:
    paths = sorted(glob.glob(os.path.join(directory, "step_*.bin")))
    if not paths:
        raise FileNotFoundError(f"No snapshots found in '{directory}'")
    return paths


def _to_bgr(field: np.ndarray, cmap, vmin: float, vmax: float,
            obstacle: np.ndarray) -> np.ndarray:
    # flip y so domain-bottom (y=0) appears at image-bottom
    norm = np.clip((field - vmin) / (vmax - vmin + 1e-12), 0.0, 1.0)
    rgb  = (cmap(norm[:, ::-1].T)[:, :, :3] * 255).astype(np.uint8)
    rgb[obstacle[:, ::-1].T] = 0x88
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _draw_obstacle_outline(img: np.ndarray, obstacle: np.ndarray,
                            scale_x: float, scale_y: float) -> None:
    """Draw a smooth anti-aliased contour of the obstacle onto img (in-place)."""
    mask = (obstacle[:, ::-1].T * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cnt in contours:
        cnt = cnt.astype(np.float32)
        cnt[:, 0, 0] *= scale_x
        cnt[:, 0, 1] *= scale_y
        cv2.polylines(img, [cnt.astype(np.int32)], isClosed=True,
                      color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)


def _render(snap: dict, speed_max: float, vlim: float,
            w: int = 1400, h: int = 700) -> np.ndarray:
    obs = snap["obstacle"]
    top    = _to_bgr(snap["speed"],     CMAP_SPEED,  0,     speed_max, obs)
    bottom = _to_bgr(snap["vorticity"], CMAP_VORTEX, -vlim, vlim,      obs)
    panel_h = h // 2
    top    = cv2.resize(top,    (w, panel_h), interpolation=cv2.INTER_NEAREST)
    bottom = cv2.resize(bottom, (w, panel_h), interpolation=cv2.INTER_NEAREST)
    sx = w / obs.shape[0]
    sy = panel_h / obs.shape[1]
    _draw_obstacle_outline(top,    obs, sx, sy)
    _draw_obstacle_outline(bottom, obs, sx, sy)
    return np.vstack([top, bottom])


def _limits(snaps: list) -> tuple[float, float]:
    speed_max = max(np.percentile(s["speed"], 99)           for s in snaps) or 0.15
    vlim      = max(np.percentile(np.abs(s["vorticity"]), 98) for s in snaps) or 0.01
    return speed_max, vlim


def play(directory: str, fps: int = 30):
    paths     = sorted_snapshots(directory)
    step_nums = [int(os.path.splitext(os.path.basename(p))[0].replace("step_", ""))
                 for p in paths]

    print(f"loading {len(paths)} snapshots ...")
    snaps = [load_snapshot(p) for p in paths]
    speed_max, vlim = _limits(snaps)

    print("pre-rendering ...")
    frames = [_render(s, speed_max, vlim) for s in snaps]
    del snaps

    print(f"playing  Space=pause  A/D=step  Q=quit")
    cv2.namedWindow("LBM", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("LBM", frames[0].shape[1], frames[0].shape[0])

    idx, paused, delay = 0, False, max(1, 1000 // fps)

    while True:
        frame = frames[idx].copy()
        cv2.putText(frame, f"step {step_nums[idx]:,}  ({'PAUSED' if paused else f'{fps}fps'})",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("LBM", frame)

        key = cv2.waitKeyEx(0 if paused else delay) & 0xFFFFFF
        if   key in (ord('q'), ord('Q'), 27):   break
        elif key == ord(' '):                    paused = not paused
        elif key in (ord('d'), 2555904):         idx = (idx + 1) % len(frames)
        elif key in (ord('a'), 2424832):         idx = (idx - 1) % len(frames)

        if not paused:
            idx = (idx + 1) % len(frames)

    cv2.destroyAllWindows()


def animate(directory: str, output_path: str, fps: int = 30):
    paths     = sorted_snapshots(directory)
    step_nums = [int(os.path.splitext(os.path.basename(p))[0].replace("step_", ""))
                 for p in paths]

    print(f"loading {len(paths)} snapshots ...")
    snaps = [load_snapshot(p) for p in paths]
    speed_max, vlim = _limits(snaps)

    print(f"rendering {len(snaps)} frames → {output_path}")
    with imageio.get_writer(output_path, fps=fps) as writer:
        for i, snap in enumerate(snaps):
            frame = _render(snap, speed_max, vlim)
            cv2.putText(frame, f"step {step_nums[i]:,}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if i % 200 == 0:
                print(f"  {i}/{len(snaps)}")

    print(f"saved → {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulation", default="latest", help="simulation name")
    parser.add_argument("--dir", default=OUTPUT_DIR, help="directory containing simulations")
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--output",  default=None)
    parser.add_argument("--fps",     type=int, default=30)
    args = parser.parse_args()

    sim_dir = os.path.join(args.dir, args.simulation) if args.simulation else args.dir
    if args.animate:
        animate(sim_dir, args.output or "animation.mp4", fps=args.fps)
    else:
        play(sim_dir, fps=args.fps)


if __name__ == "__main__":
    main()
