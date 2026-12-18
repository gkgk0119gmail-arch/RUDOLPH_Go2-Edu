#!/usr/bin/env python3
"""Head camera intrinsics from a recorded ChArUco board (conda env cvdet: PYTHONNOUSERSITE=1).

    python calib_intrinsics.py board --paper a3 --square 45        # printable PDF, print at 100 % and measure one square
    python calib_intrinsics.py run data/<name> --square 45.0 [--out calib/headcam.json]

run takes a 'rec_gs.sh cam' session (or an mp4), picks sharp frames that differ from each other, fits a fisheye and a
pinhole + radtan model and keeps the one with the lower error on frames that were NOT used for the fit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from gs_io import H, W, Camera, Session, sharpness

NX_SQ, NY_SQ, MARK = 8, 5, 0.75                           # squares, marker side / square side
PAPER = {"a4": (297, 210), "a3": (420, 297), "a2": (594, 420)}


def board(square):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    return cv2.aruco.CharucoBoard((NX_SQ, NY_SQ), float(square), float(square) * MARK, d)


def make_board(paper, square, out):
    pw, ph = PAPER[paper]
    bw, bh = NX_SQ * square, NY_SQ * square
    if bw > pw - 10 or bh > ph - 10:
        raise SystemExit("board %g x %g mm does not fit on %s" % (bw, bh, paper))
    dpi = 300
    px = lambda mm: int(round(mm / 25.4 * dpi))
    page = np.full((px(ph), px(pw)), 255, np.uint8)
    img = board(square).generateImage((px(bw), px(bh)), marginSize=0)
    y, x = (page.shape[0] - img.shape[0]) // 2, (page.shape[1] - img.shape[1]) // 2
    page[y:y + img.shape[0], x:x + img.shape[1]] = img
    cv2.putText(page, "RUDOLPH ChArUco %dx%d, square %g mm - print at 100 %%, measure a square" % (NX_SQ, NY_SQ, square),
                (x, page.shape[0] - px(3)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 90, 2)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(pw / 25.4, ph / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(page, cmap="gray", vmin=0, vmax=255, interpolation="none", aspect="auto")
    ax.axis("off")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    print("wrote", out)


def frames(src):
    p = Path(src)
    if p.is_dir():
        yield from Session(p, ros=False).images()
        return
    cap, i = cv2.VideoCapture(str(p)), 0
    while True:
        ok, im = cap.read()
        if not ok:
            return
        yield i, im
        i += 1


def detect(src, square, step):
    b = board(square)
    det = cv2.aruco.CharucoDetector(b)
    obj_all, views, n, size = b.getChessboardCorners(), [], 0, None
    for i, im in frames(src):
        if i % step:
            continue
        n += 1
        size = im.shape[1::-1]
        c, ids, _, _ = det.detectBoard(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if ids is None or len(ids) < 10:
            continue
        o, u = obj_all[ids.ravel()].astype(np.float64), c.reshape(-1, 2).astype(np.float64)
        if min(np.ptp(o[:, 0]), np.ptp(o[:, 1])) < 1.5 * square:          # nearly one line of corners: no pose from it
            continue
        views.append(dict(i=i, obj=o, uv=u, ids=ids.ravel(), sharp=sharpness(im)))
    print("board seen in %d of %d frames looked at" % (len(views), n))
    return views, size


def select(views, n_max):
    """sharper half first, then farthest-point picking over where the board is, how big and how tilted it looks."""
    if len(views) > 2 * n_max:
        med = np.median([v["sharp"] for v in views])
        views = [v for v in views if v["sharp"] >= med]
    d = []
    for v in views:
        Hm = cv2.findHomography(v["obj"][:, :2], v["uv"])[0]
        s = np.ptp(v["obj"][:, :2], axis=0).max()
        ctr = v["uv"].mean(0) / [W / 2, H / 2]
        d.append(np.r_[ctr, np.log(np.sqrt(abs(np.linalg.det(Hm[:2, :2] / Hm[2, 2]))) * s / 100), Hm[2, :2] / Hm[2, 2] * s * 2])
    d = np.array(d)
    pick = [int(np.argmax(np.linalg.norm(d - d.mean(0), axis=1)))]
    while len(pick) < min(n_max, len(d)):
        r = np.linalg.norm(d[:, None] - d[pick][None], axis=2).min(1)
        pick.append(int(np.argmax(r)))
    return [views[i] for i in pick]


def fit(views, kind, size):
    f0 = 0.6 * size[0]
    K = np.array([[f0, 0, size[0] / 2], [0, f0, size[1] / 2], [0, 0, 1]], float)
    views = list(views)
    if kind == "radtan":
        _, K, D, _, _ = cv2.calibrateCamera([v["obj"].astype(np.float32) for v in views],
                                            [v["uv"].astype(np.float32) for v in views], size, K, None,
                                            flags=cv2.CALIB_USE_INTRINSIC_GUESS)
        return Camera(K, D, kind, size)
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9)
    while True:
        try:
            _, Kf, D, _, _ = cv2.fisheye.calibrate([v["obj"].reshape(-1, 1, 3) for v in views],
                                                   [v["uv"].reshape(-1, 1, 2) for v in views], size, K.copy(),
                                                   np.zeros((4, 1)), flags=flags, criteria=crit)
            return Camera(Kf, D, kind, size)
        except cv2.error:                                 # one bad view stops cv2.fisheye: take out the smallest board
            if len(views) <= 8:
                return None
            views.remove(min(views, key=lambda v: np.ptp(v["uv"], axis=0).prod()))


def errors(cam, views):
    """reprojection error (px) of every corner, board pose re-fitted per view on undistorted rays."""
    out = []
    for v in views:
        r = cam.rays(v["uv"])
        ok, rv, tv = cv2.solvePnP(v["obj"], r[:, :2] / r[:, 2:], np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        ok, rv, tv = cv2.solvePnP(v["obj"], r[:, :2] / r[:, 2:], np.eye(3), None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        P = v["obj"] @ cv2.Rodrigues(rv)[0].T + tv.ravel()
        out.append(np.linalg.norm(cam.project(P) - v["uv"], axis=1))
    return np.concatenate(out) if out else np.array([np.inf])


def run(a):
    views, size = detect(a.src, a.square, a.step)
    if len(views) < 25:
        raise SystemExit("only %d usable board views, 25 or more needed: record again, slower and closer" % len(views))
    pick = select(views, a.views)
    test, train = pick[::4], [v for i, v in enumerate(pick) if i % 4]
    res = {}
    for kind in ("fisheye", "radtan"):
        cam = fit(train, kind, size)
        if cam is None:
            print("%s: no solution" % kind)
            continue
        e = errors(cam, train)                            # drop the corners' worst views once, then fit again
        lim = 3 * np.median(e)
        good = [v for v in train if np.median(errors(cam, [v])) < max(lim, 1.0)]
        cam = fit(good, kind, size) or cam
        et, eh = errors(cam, good), errors(cam, test)
        res[kind] = (np.sqrt(np.mean(eh ** 2)), cam)
        print("%-8s fit RMS %.3f px (%d views), held-out RMS %.3f px (%d views), f = %.1f / %.1f, c = %.1f / %.1f" % (
            kind, np.sqrt(np.mean(et ** 2)), len(good), res[kind][0], len(test), cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]))
    if not res:
        raise SystemExit("no model could be fitted")
    kind = min(res, key=lambda k: res[k][0])
    err, cam = res[kind]
    uv = np.concatenate([v["uv"] for v in pick])
    grid = np.histogram2d(uv[:, 0], uv[:, 1], bins=(8, 5), range=((0, size[0]), (0, size[1])))[0].T
    empty = int((grid < 5).sum())
    r = cam.rays([[0, size[1] / 2], [size[0] - 1, size[1] / 2], [size[0] / 2, 0], [size[0] / 2, size[1] - 1]])
    fov = [np.degrees(np.arccos(np.clip(r[i] @ r[i + 1], -1, 1))) for i in (0, 2)]
    print("kept %s: FOV %.1f x %.1f deg, %d of 40 image cells without corners%s" % (
        kind, fov[0], fov[1], empty, "" if empty <= 4 else "  <- record again with the board at the image edges"))
    if err > 1.0:
        print("! held-out error above 1 px: check that the printed square size is right and the board is flat")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(out.read_text()) if out.exists() else {}
    if "T_BC" in old:
        print("! %s had an extrinsic made with the old intrinsics: removed, run calib_cam_imu.py again" % out)
    out.write_text(json.dumps(dict(kind=kind, size=list(size), K=cam.K.tolist(), D=cam.D.tolist(), intr_rms_px=float(err),
                                   intr_views=len(train), intr_empty_cells=empty, intr_source=str(a.src)), indent=1))
    print("wrote", out)
    best = max(views, key=lambda v: np.ptp(v["uv"], axis=0).prod())
    Kn, m = cam.undistort_maps(0.5 * cam.K[0, 0], size)
    for i, im in frames(a.src):
        if i == best["i"]:
            cv2.imwrite(str(out.with_name(out.stem + "_undistorted.jpg")),
                        np.hstack([im, cv2.remap(im, m[0], m[1], cv2.INTER_LINEAR)]))
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("board")
    b.add_argument("--paper", choices=list(PAPER), default="a3")
    b.add_argument("--square", type=float, default=45.0, help="mm")
    b.add_argument("--out", default="out/charuco_board.pdf")
    r = sub.add_parser("run")
    r.add_argument("src")
    r.add_argument("--square", type=float, required=True, help="measured on the print, mm")
    r.add_argument("--out", default="calib/headcam.json")
    r.add_argument("--step", type=int, default=3)
    r.add_argument("--views", type=int, default=60)
    a = ap.parse_args()
    make_board(a.paper, a.square, a.out) if a.cmd == "board" else run(a)
