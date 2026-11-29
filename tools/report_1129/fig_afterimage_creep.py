"""Report item 1: tripod afterimage of the 11-29 demo (crawling under the duct-hose arch) + the robot's own view.

    python3 tools/report_1129/fig_afterimage_creep.py
Inputs (not in git): cv/data/demo_1129/image3.png (empty background), image2 / image6 / image8 (approach, crouched
under the hose, past it; 640x295 with black side bands, cropped, never upscaled), demo1.mp4 head camera at 8 / 27 / 32 s
(paired with the photos by the user). No nav log covers demo1 (21:57:14-22:00:02; logs at 21:47, 21:52, 21:55), so the
labels carry no body height.
"""
import cv2
import numpy as np

from afterimage import align, masks_for, track_point
from style import INK, MUTED, NODE, ROOT, note, plt, save, title

D = ROOT / "cv/data/demo_1129"
SHOTS = [("image2.png", 8.0, "접근"), ("image6.png", 27.0, "호스 밑에서 숙임"), ("image8.png", 32.0, "통과 후")]
COL = NODE["nav"]


def crop_bands(im, thr=12):
    col = im.mean(axis=(0, 2))
    keep = np.nonzero(col > thr)[0]
    return keep[0], keep[-1] + 1


def frame_at(t):
    cap = cv2.VideoCapture(str(D / "demo1.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def main():
    raw = [cv2.imread(str(D / "image3.png"))] + [cv2.imread(str(D / f)) for f, *_ in SHOTS]
    x0, x1 = crop_bands(raw[0])
    ims = [r[:, x0:x1] for r in raw]
    ims = align(ims)                                   # tripod: tiny shifts only
    bg, fr = ims[0], ims[1:]
    A = masks_for(fr, bg, thresh=30, min_area_frac=0.004, keep=1, feather=1.2)
    alphas = [0.45, 0.7, 1.0]
    out = bg.astype(np.float32)
    for a, f, al in zip(A, fr, alphas):
        out = out * (1 - a[..., None] * al) + f.astype(np.float32) * a[..., None] * al
    comp = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2RGB)
    pts = [track_point(a, "centroid") for a in A]

    fig = plt.figure(figsize=(16, 10))
    title(fig, "시연 (11-29): 덕트 호스 아치 밑을 숙여 지나가기",
          "위: 삼각대 사진 3장을 빈 배경 위에 겹친 잔상 (앞선 순간일수록 흐리게) · 아래: 같은 순간 루돌프 머리 카메라 · 번호 일치")
    H, W = comp.shape[:2]
    axw = 0.45                                         # ~2x the 524 px source on screen, no resampling filter
    axh = axw * 16 / 10 * H / W
    ax = fig.add_axes([(1 - axw) / 2, 0.88 - axh, axw, axh])
    ax.imshow(comp, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    xy = np.array([p for p in pts if p is not None])
    ax.plot(xy[:, 0], xy[:, 1], color="white", lw=5, alpha=0.9, zorder=3)
    ax.plot(xy[:, 0], xy[:, 1], color=COL, lw=2.4, ls="--", zorder=4)
    ax.annotate("", xy=xy[-1], xytext=xy[-1] - (xy[-1] - xy[-2]) * 0.25,
                arrowprops=dict(arrowstyle="-|>", color=COL, lw=2.4, mutation_scale=18), zorder=5)
    for i, p in enumerate(pts):
        if p is None:
            continue
        ax.text(p[0], max(p[1] - H * 0.2, H * 0.08), "①②③"[i], fontsize=17, weight="bold", color=COL, ha="center", va="center",
                zorder=6, bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=COL, lw=1.5))
    # robot's view
    w = 0.29
    for i, (f, t, lab) in enumerate(SHOTS):
        img = frame_at(t)
        ih = w * 16 / 10 * img.shape[0] / img.shape[1]
        ax2 = fig.add_axes([0.04 + i * (w + 0.025), 0.1, w, ih])
        ax2.imshow(img)
        ax2.set_xticks([])
        ax2.set_yticks([])
        for s in ax2.spines.values():
            s.set_color(COL)
            s.set_linewidth(1.6)
        fig.text(0.04 + i * (w + 0.025), 0.105 + ih + 0.008, f"{'①②③'[i]} {lab}  · 루돌프 시점", fontsize=13,
                 weight="bold", color=INK, va="bottom")
    note(fig, f"삼각대 사진은 원본 {W}×{H} (검은 띠만 잘라 냄, 업스케일 없음) · 잔상 = 빈 배경 사진과의 색 차이로 로봇만 오려 겹침 · "
              "머리 카메라 컷: demo1.mp4 8 / 27 / 32 s (사진과 같은 순간으로 지정) · 이 구간의 항법 로그가 없어 몸 높이 값은 넣지 않음",
         y=0.012)
    save(fig, "r1_afterimage_creep.png")


if __name__ == "__main__":
    main()
