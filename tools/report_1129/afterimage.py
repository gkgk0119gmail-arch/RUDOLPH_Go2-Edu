"""Afterimage (stroboscopic) composite of the robot crawling under an obstacle, from a fixed-camera burst or video.

    # burst photos (same tripod, same framing), or a video (frames extracted with ffmpeg)
    python3 tools/report_1129/afterimage.py --src photos_dir/        --out docs/images/report_1129/r1_creep_afterimage.png
    python3 tools/report_1129/afterimage.py --src demo.mp4 --t0 3 --t1 11 --fps 6 --n 7 --out ...
Options:
    --n 7            how many robot poses to paste (evenly spaced in time), or --pick 0,5,9,... (frame indices)
    --bg median      background = per-pixel median over all frames (robot moves -> it disappears);
                     or --bg path/to/empty.jpg (a shot without the robot, best)
    --align          remove small camera shake: ECC affine alignment of every frame to the first one
    --thresh 28      mask = colour difference to the background (Lab, 0-255 scale) > thresh, then cleaned
    --alpha 0.35 1   opacity of the first .. last pasted pose (older poses fade)
    --track bottom   trajectory point per frame: mask "bottom" centre (feet / body underside) or "centroid"
    --roi x0,y0,x1,y1  only look for the robot inside this box (pixels; e.g. exclude people walking around)
    --label "0 s,2 s,..."  text next to each pose (default: time in s for videos)
Steps: load (+ffmpeg extract) -> optional align -> background -> per-frame mask (Lab difference, open/close, keep the
largest blobs inside ROI, feather) -> paste selected poses over the background oldest first with rising alpha -> draw
the trajectory through all frames (thin) and markers at the pasted poses -> save. --debug writes the masks too.
Works on any fixed-camera sequence; tested on a synthetic sequence (--selftest).
"""
import argparse
import glob
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG")


def load_frames(src, t0=None, t1=None, fps=6.0, max_side=2400):
    """-> list of BGR frames, list of times (s; None for photos)."""
    src = Path(src)
    if src.is_dir():
        files = sorted(f for f in glob.glob(str(src / "*")) if f.endswith(IMG_EXT))
        frames = [cv2.imread(f) for f in files]
        times = [None] * len(frames)
    else:
        tmp = tempfile.mkdtemp(prefix="afterimage_")
        cmd = ["ffmpeg", "-loglevel", "error", "-y"]
        if t0 is not None:
            cmd += ["-ss", str(t0)]
        cmd += ["-i", str(src)]
        if t1 is not None:
            cmd += ["-t", str(t1 - (t0 or 0))]
        cmd += ["-vf", f"fps={fps}", os.path.join(tmp, "f_%05d.png")]
        subprocess.run(cmd, check=True)
        files = sorted(glob.glob(os.path.join(tmp, "f_*.png")))
        frames = [cv2.imread(f) for f in files]
        times = [(t0 or 0) + i / fps for i in range(len(frames))]
        shutil.rmtree(tmp, ignore_errors=True)
    if not frames:
        raise SystemExit(f"no frames from {src}")
    h, w = frames[0].shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        frames = [cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) for f in frames]
    frames = [cv2.resize(f, (frames[0].shape[1], frames[0].shape[0])) for f in frames]   # same size
    return frames, times


def align(frames):
    """ECC affine alignment of every frame to the first (tripod shake, phone burst)."""
    ref = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    small = 0.5
    ref_s = cv2.resize(ref, None, fx=small, fy=small)
    out = [frames[0]]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    for f in frames[1:]:
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32), None, fx=small, fy=small)
        M = np.eye(2, 3, dtype=np.float32)
        try:
            _, M = cv2.findTransformECC(ref_s, g, M, cv2.MOTION_AFFINE, crit, None, 5)
            M[:, 2] /= small
        except cv2.error:
            pass                                    # keep unaligned if ECC fails
        out.append(cv2.warpAffine(f, M, (f.shape[1], f.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE))
    return out


def masks_for(frames, bg, thresh=28, roi=None, min_area_frac=0.002, keep=2, feather=5):
    bg_lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    H, W = bg.shape[:2]
    k = max(3, int(round(min(H, W) / 200)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = []
    for f in frames:
        d = np.linalg.norm(cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32) - bg_lab, axis=2)
        m = (d > thresh).astype(np.uint8)
        if roi:
            x0, y0, x1, y1 = roi
            r = np.zeros_like(m)
            r[y0:y1, x0:x1] = 1
            m &= r
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=3)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        areas = st[1:, cv2.CC_STAT_AREA]
        order = np.argsort(-areas)[:keep]
        m2 = np.zeros_like(m)
        for i in order:
            if areas[i] >= min_area_frac * H * W:
                m2[lab == i + 1] = 1
        # fill holes (dark body parts close to the background colour)
        cnts, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(m2, cnts, -1, 1, thickness=cv2.FILLED)
        a = cv2.GaussianBlur(m2.astype(np.float32), (0, 0), feather) if feather else m2.astype(np.float32)
        out.append(np.clip(a * 1.15, 0, 1))
    return out


def track_point(a, mode="bottom"):
    m = a > 0.5
    if not m.any():
        return None
    ys, xs = np.nonzero(m)
    if mode == "centroid":
        return float(xs.mean()), float(ys.mean())
    yb = np.percentile(ys, 97)
    sel = ys >= yb - 0.02 * m.shape[0]
    return float(xs[sel].mean()), float(yb)


def compose(frames, times, n=7, pick=None, bg="median", do_align=False, thresh=28, alpha=(0.35, 1.0), track="bottom",
            roi=None, labels=None, line_color=(40, 40, 220), debug_dir=None):
    if do_align:
        frames = align(frames)
    if bg == "median":
        stack = np.stack(frames[:: max(1, len(frames) // 60)])
        bgimg = np.median(stack, axis=0).astype(np.uint8)
    else:
        bgimg = cv2.resize(cv2.imread(bg), (frames[0].shape[1], frames[0].shape[0]))
    A = masks_for(frames, bgimg, thresh, roi)
    idx = pick if pick is not None else list(np.round(np.linspace(0, len(frames) - 1, n)).astype(int))
    out = bgimg.astype(np.float32)
    for j, i in enumerate(idx):
        al = alpha[0] + (alpha[1] - alpha[0]) * (j / max(1, len(idx) - 1))
        a = (A[i] * al)[..., None]
        out = out * (1 - a) + frames[i].astype(np.float32) * a
    out = out.astype(np.uint8)
    # trajectory: all frames, smoothed
    pts = [track_point(a, track) for a in A]
    good = [(i, p) for i, p in enumerate(pts) if p is not None]
    H, W = out.shape[:2]
    lw = max(2, int(round(min(H, W) / 300)))
    if len(good) > 2:
        xy = np.array([p for _, p in good])
        k = 5 if len(xy) >= 7 else 1
        if k > 1:
            pad = np.pad(xy, ((k // 2, k // 2), (0, 0)), mode="edge")
            xy = np.stack([np.convolve(pad[:, d], np.ones(k) / k, mode="valid") for d in (0, 1)], 1)
        cv2.polylines(out, [xy.astype(np.int32).reshape(-1, 1, 2)], False, (255, 255, 255), lw + 3, cv2.LINE_AA)
        cv2.polylines(out, [xy.astype(np.int32).reshape(-1, 1, 2)], False, line_color, lw, cv2.LINE_AA)
    for j, i in enumerate(idx):
        if pts[i] is None:
            continue
        x, y = map(int, pts[i])
        cv2.circle(out, (x, y), lw * 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (x, y), lw * 2, line_color, -1, cv2.LINE_AA)
        lab = labels[j] if labels else (f"{times[i] - times[idx[0]]:.1f} s" if times[i] is not None else None)
        if lab:
            fs = min(H, W) / 900
            cv2.putText(out, lab, (x + lw * 4, y - lw * 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), lw + 3,
                        cv2.LINE_AA)
            cv2.putText(out, lab, (x + lw * 4, y - lw * 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (30, 30, 30), lw,
                        cv2.LINE_AA)
    if debug_dir:
        Path(debug_dir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(debug_dir) / "background.png"), bgimg)
        for i in idx:
            cv2.imwrite(str(Path(debug_dir) / f"mask_{i:04d}.png"), (A[i] * 255).astype(np.uint8))
    return out, bgimg, idx


def selftest(out):
    """Synthetic fixed-camera sequence: textured room, a 'robot' box that lowers under a bar and stands up again."""
    rng = np.random.default_rng(0)
    H, W = 540, 960
    bg = np.full((H, W, 3), 200, np.uint8)
    bg[380:] = (120, 130, 140)                                       # floor
    bg = cv2.add(bg, rng.integers(0, 18, (H, W, 3), dtype=np.uint8))
    cv2.rectangle(bg, (420, 230), (560, 250), (60, 60, 60), -1)      # overhead bar
    frames = []
    for t in np.linspace(0, 1, 24):
        f = bg.copy()
        x = int(120 + 700 * t)
        under = 380 < x + 60 < 620
        h = 90 if under else 150
        cv2.rectangle(f, (x, 380 - h), (x + 120, 380), (30, 120, 200), -1)
        cv2.rectangle(f, (x + 10, 380 - h + 10), (x + 50, 380 - h + 40), (20, 20, 20), -1)
        f = cv2.add(f, rng.integers(0, 6, (H, W, 3), dtype=np.uint8))
        frames.append(f)
    img, _, idx = compose(frames, [i / 6 for i in range(len(frames))], n=6)
    cv2.imwrite(out, img)
    print("selftest ->", out, "poses", idx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=float)
    ap.add_argument("--t1", type=float)
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--pick")
    ap.add_argument("--bg", default="median")
    ap.add_argument("--align", action="store_true")
    ap.add_argument("--thresh", type=float, default=28)
    ap.add_argument("--alpha", type=float, nargs=2, default=(0.35, 1.0))
    ap.add_argument("--track", default="bottom", choices=("bottom", "centroid"))
    ap.add_argument("--roi")
    ap.add_argument("--label")
    ap.add_argument("--debug")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(a.out)
        raise SystemExit
    fr, ts = load_frames(a.src, a.t0, a.t1, a.fps)
    print(f"{len(fr)} frames {fr[0].shape[1]}x{fr[0].shape[0]}")
    img, _, idx = compose(fr, ts, n=a.n, pick=[int(x) for x in a.pick.split(",")] if a.pick else None, bg=a.bg,
                          do_align=a.align, thresh=a.thresh, alpha=tuple(a.alpha), track=a.track,
                          roi=[int(x) for x in a.roi.split(",")] if a.roi else None,
                          labels=a.label.split(",") if a.label else None, debug_dir=a.debug)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, img)
    print("wrote", a.out, "poses", idx)
