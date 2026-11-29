"""Report item 1: tripod afterimage of the 11-29 demo (crawling under the duct-hose arch) + the robot's own view.

    python3 tools/report_1129/fig_afterimage_creep.py
Inputs (not in git): cv/data/demo_1129/tripod_hd/IMG_8925-8928.png (2556x1179, 16-bit, black side bands cropped,
never upscaled), demo1.mp4 head camera, deploy/logs/demo_1129/hipan_low_20261129_214557.bin (low-level log, NX clock,
start 21:45:57 + t; cmd[:, 3] = commanded body height).
ORDER = the photo sequence (assumed far -> under the hose -> near; swap the entries if the direction is the other way).
HEAD = head-camera times in demo1.mp4 (recording start 21:57:14 NX): 8 s approach, 73 s crouched (h min 0.20 m),
88 s past the arch. Provisional until the tripod video timestamps arrive.
"""
import datetime
import sys

import cv2
import numpy as np

from afterimage import align, masks_for, track_point
from style import INK, NODE, ROOT, note, plt, save, title

sys.path.insert(0, str(ROOT / "deploy"))
import read_hipan_log  # noqa: E402

D = ROOT / "cv/data/demo_1129"
ORDER = [("IMG_8925.png", "멀리서 접근"), ("IMG_8927.png", "호스 밑에서 숙임"), ("IMG_8928.png", "통과 후")]
BG = "IMG_8926.png"
HEAD = [8.0, 73.0, 88.0]
VID0 = datetime.datetime(2026, 11, 29, 21, 57, 14)          # demo1.mp4 start (NX clock)
LOG0 = datetime.datetime(2026, 11, 29, 21, 45, 57)          # hipan_low log start
COL = NODE["nav"]


def read16(name):
    im = cv2.imread(str(D / "tripod_hd" / name), cv2.IMREAD_UNCHANGED)
    return (im.astype(np.float32) / 257.0).round().astype(np.uint8)


def crop_bands(im):
    col = im.mean(axis=(0, 2))
    keep = np.nonzero(col > col.max() * 0.05)[0]
    return keep[0] + 2, keep[-1] - 1


def frame_at(t):
    cap = cv2.VideoCapture(str(D / "demo1.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def heights():
    L = read_hipan_log.load(ROOT / "deploy/logs/demo_1129/hipan_low_20261129_214557.bin")
    off = (VID0 - LOG0).total_seconds()
    out = []
    for t in HEAD:
        m = np.abs(L["t"] - (off + t)) < 0.5
        out.append(float(L["cmd"][m, 3].min()) if m.any() else None)
    return out


def main():
    raw = [read16(BG)] + [read16(f) for f, _ in ORDER]
    x0, x1 = crop_bands(raw[0])
    ims = align([r[:, x0:x1] for r in raw])
    bg, fr = ims[0], ims[1:]
    A = masks_for(fr, bg, thresh=26, min_area_frac=0.002, keep=1, feather=2.5)
    alphas = [0.45, 0.7, 1.0]
    out = bg.astype(np.float32)
    for a, f, al in zip(A, fr, alphas):
        out = out * (1 - a[..., None] * al) + f.astype(np.float32) * a[..., None] * al
    comp = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2RGB)
    pts = [track_point(a, "centroid") for a in A]
    hs = heights()

    H, W = comp.shape[:2]
    fig = plt.figure(figsize=(16, 13))
    title(fig, "시연 (11-29): 덕트 호스 아치 밑을 숙여 지나가기",
          "위: 삼각대 사진 3장을 빈 배경 위에 겹친 잔상 (앞선 순간일수록 흐리게) · 아래: 루돌프 머리 카메라 · 번호 일치")
    axw = 0.8
    axh = axw * 16 / 13 * H / W
    ax = fig.add_axes([(1 - axw) / 2, 0.895 - axh, axw, axh])
    ax.imshow(comp)
    ax.set_xticks([])
    ax.set_yticks([])
    xy = np.array([p for p in pts if p is not None])
    ax.plot(xy[:, 0], xy[:, 1], color="white", lw=6, alpha=0.9, zorder=3)
    ax.plot(xy[:, 0], xy[:, 1], color=COL, lw=3, ls="--", zorder=4)
    ax.annotate("", xy=xy[-1], xytext=xy[-1] - (xy[-1] - xy[-2]) * 0.15,
                arrowprops=dict(arrowstyle="-|>", color=COL, lw=3, mutation_scale=24), zorder=5)
    for i, p in enumerate(pts):
        if p is not None:
            ax.text(p[0], max(p[1] - H * 0.17, H * 0.05), "①②③"[i], fontsize=22, weight="bold", color=COL,
                    ha="center", va="center", zorder=6,
                    bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=COL, lw=1.8))
    w = 0.29
    for i, ((_, lab), t, h) in enumerate(zip(ORDER, HEAD, hs)):
        img = frame_at(t)
        ih = w * 16 / 13 * img.shape[0] / img.shape[1]
        ax2 = fig.add_axes([0.04 + i * (w + 0.025), 0.06, w, ih])
        ax2.imshow(img)
        ax2.set_xticks([])
        ax2.set_yticks([])
        crouch = h is not None and h < 0.25
        for s in ax2.spines.values():
            s.set_color(COL if crouch else "#c9ced6")
            s.set_linewidth(2 if crouch else 1)
        htxt = f" · 몸 높이 명령 {h:.2f} m" if h is not None else ""
        fig.text(0.04 + i * (w + 0.025), 0.065 + ih + 0.006, f"{'①②③'[i]} {lab}{htxt}", fontsize=12.5,
                 weight="bold", color=COL if crouch else INK, va="bottom")
    note(fig, f"삼각대 사진: 원본 {W}×{H} (검은 띠만 잘라 냄, 업스케일 없음), 빈 배경 사진과의 색 차이로 로봇만 오려 겹침 · "
              f"머리 카메라: demo1.mp4 {HEAD[0]:.0f} / {HEAD[1]:.0f} / {HEAD[2]:.0f} s · 몸 높이 = 하위 보행 로그(NX 시계)의 그 순간 ±0.5 s 최솟값 (평소 0.30 m)\n"
              "진행 방향(먼 쪽 → 가까운 쪽)과 머리 카메라 시각은 삼각대 영상 타임스탬프로 최종 확인 예정", y=0.008)
    save(fig, "r1_afterimage_creep.png")


if __name__ == "__main__":
    main()
