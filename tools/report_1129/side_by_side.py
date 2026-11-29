"""Camera photo (or afterimage) next to the RViz view of the same moment: one report figure, or a synced video / GIF.

Figure (16:9 PNG, report style):
    python3 tools/report_1129/side_by_side.py fig --photo r1_creep_afterimage.png --rviz rviz_shot.png \
        --title "숙여 지나가기: 카메라와 로봇이 본 지도" --left "삼각대 카메라 (잔상 합성)" \
        --right "RViz: PGO 지도 · 2.5D 지형 · 경로" --rviz-crop 200,80,1700,1000 --out docs/images/report_1129/r1_creep_camera_rviz.png
    --rviz can also be a video with --rviz-t 12.4 (seconds) to grab that frame; --legend adds the RViz colour key.
Video (both sides scaled to the same height, then hstack; optional time offset between the two recordings):
    python3 tools/report_1129/side_by_side.py video --photo cam.mp4 --rviz rviz.mp4 --offset 1.8 --t0 5 --t1 25 \
        --out demo_side.mp4 [--gif demo_side.gif --gif-width 1280 --gif-fps 10]
    offset = rviz time - camera time of the same event (e.g. the moment the robot starts walking).
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

LEGEND = [("#1f2328", "막힘"), ("#2563c9", "숙이면 통과"), ("#ffffff", "통과"), ("#d62728", "로봇 경로"),
          ("#d9730d", "목표점")]


def grab(path, t=None, crop=None):
    p = Path(path)
    if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm", ".avi"):
        tmp = Path(tempfile.mkdtemp()) / "f.png"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(t or 0), "-i", str(p), "-frames:v", "1",
                        str(tmp)], check=True)
        p = tmp
    im = Image.open(p).convert("RGB")
    if crop:
        im = im.crop(tuple(int(v) for v in crop.split(",")))
    return im


def fig_mode(a):
    from style import INK, MUTED, note, plt, save, title
    L, R = grab(a.photo, a.photo_t, a.photo_crop), grab(a.rviz, a.rviz_t, a.rviz_crop)
    fig = plt.figure(figsize=(16, 9))
    title(fig, a.title, a.sub)
    # two panels; widths follow the image aspect ratios so both fill the same height
    rl, rr = L.width / L.height, R.width / R.height
    hmax, wtot = 0.7, 0.97
    h = min(hmax, wtot / (rl + rr) * 16 / 9)
    wl, wr = h * rl * 9 / 16, h * rr * 9 / 16
    x0 = (1 - (wl + wr + 0.012)) / 2
    y0 = 0.12 + (hmax - h) / 2
    for k, (im, x, w, cap) in enumerate(((L, x0, wl, a.left), (R, x0 + wl + 0.012, wr, a.right))):
        ax = fig.add_axes([x, y0, w, h])
        ax.imshow(np.asarray(im))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#c9ced6")
        fig.text(x, y0 + h + 0.012, cap, fontsize=13, weight="bold", color=INK, va="bottom")
    if a.legend:
        xx = x0 + wl + 0.012
        for c, lab in LEGEND:
            fig.text(xx, y0 - 0.035, "■", color=c, fontsize=13, va="center",
                     bbox=None if c != "#ffffff" else dict(boxstyle="square,pad=0", fc="none", ec="#9aa3ad", lw=0.6))
            fig.text(xx + 0.014, y0 - 0.035, lab, fontsize=10.5, color=INK, va="center")
            xx += 0.014 + 0.0105 * len(lab) + 0.02
    if a.note:
        note(fig, a.note)
    out = Path(a.out)
    if out.parent.name == "report_1129":
        save(fig, out.name)
    else:
        fig.savefig(out, dpi=150)
        print("wrote", out)


def video_mode(a):
    t0, t1 = a.t0 or 0.0, a.t1
    dur = ["-t", str(t1 - t0)] if t1 is not None else []
    h = a.height
    flt = (f"[0:v]scale=-2:{h},setsar=1[l];[1:v]scale=-2:{h},setsar=1[r];"
           f"[l][r]hstack=inputs=2[v]")
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", str(t0), "-i", a.photo, "-ss", str(t0 + a.offset), "-i",
           a.rviz, *dur, "-filter_complex", flt, "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf",
           "20", a.out]
    subprocess.run(cmd, check=True)
    print("wrote", a.out)
    if a.gif:
        pal = Path(tempfile.mkdtemp()) / "pal.png"
        vf = f"fps={a.gif_fps},scale={a.gif_width}:-1:flags=lanczos"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", a.out, "-vf", vf + ",palettegen=max_colors=160",
                        str(pal)], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", a.out, "-i", str(pal), "-lavfi",
                        vf + "[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4", a.gif], check=True)
        print("wrote", a.gif)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("fig", "video"))
    ap.add_argument("--photo", required=True)
    ap.add_argument("--rviz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--photo-t", type=float)
    ap.add_argument("--rviz-t", type=float)
    ap.add_argument("--photo-crop")
    ap.add_argument("--rviz-crop")
    ap.add_argument("--title", default="숙여 지나가기: 카메라로 본 모습과 로봇이 만든 지도")
    ap.add_argument("--sub", default="2026-11-29 시연 · 왼쪽 삼각대 카메라, 오른쪽 같은 시각의 RViz (PGO 지도, 2.5D 지형, 경로)")
    ap.add_argument("--left", default="카메라 (잔상 합성)")
    ap.add_argument("--right", default="RViz: PGO 지도 · 2.5D 지형 · 경로")
    ap.add_argument("--legend", action="store_true")
    ap.add_argument("--note")
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--t0", type=float)
    ap.add_argument("--t1", type=float)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--gif")
    ap.add_argument("--gif-width", type=int, default=1280)
    ap.add_argument("--gif-fps", type=int, default=10)
    a = ap.parse_args()
    fig_mode(a) if a.mode == "fig" else video_mode(a)
