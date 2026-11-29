"""Report item 1: tripod afterimage of the 11-29 demo (crawling under the duct-hose arch) + the robot's own view.

    python3 tools/report_1129/fig_afterimage_creep.py
Inputs (not in git): cv/data/demo_1129/tripod_hd/IMG_8925-8928.png (2556x1179, 16-bit, black side bands cropped,
never upscaled), demo1.mp4 head camera; crouch range 0.11-0.20 m from
deploy/logs/demo_1129/hipan_low_20261129_214557.bin (cmd[:, 3]).
Order confirmed by the user: far (8925) -> crouched under the hose (8927) -> near (8928). This pass was driven by remote
height commands (not the autonomous nav; that one is r1_demo_headcam_creep). Photo times are unknown, so no per-photo
height: only the measured crouch range of this stretch in the low-level log. Head-camera cuts are the same course,
not the same moments (demo1 8 / 73 / 88 s).
"""
import cv2
import numpy as np

from afterimage import align, masks_for, track_point
from style import INK, NODE, ROOT, note, plt, save, title


D = ROOT / "cv/data/demo_1129"
ORDER = [("IMG_8925.png", "멀리서 접근"), ("IMG_8927.png", "호스 밑에서 숙임"), ("IMG_8928.png", "통과 후")]
BG = "IMG_8926.png"
HEAD = [8.0, 73.0, 88.0]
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



def main():
    raw = [read16(BG)] + [read16(f) for f, _ in ORDER]
    x0, x1 = crop_bands(raw[0])
    ims = align([r[:, x0:x1] for r in raw])
    bg, fr = ims[0], ims[1:]
    A = masks_for(fr, bg, thresh=26, min_area_frac=0.002, keep=1, feather=2.5)
    alphas = [0.5, 0.95, 0.8]
    out = bg.astype(np.float32)
    for k in (0, 2, 1):                                # the crouched pose (2) last, on top, so the low posture shows
        a, f, al = A[k], fr[k], alphas[k]
        out = out * (1 - a[..., None] * al) + f.astype(np.float32) * a[..., None] * al
    comp = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2RGB)
    pts = [track_point(a, "centroid") for a in A]

    H, W = comp.shape[:2]
    fig = plt.figure(figsize=(16, 13))
    title(fig, "시연 (11-29): 리모컨 높이 명령으로 숙여 지나가기 — 학습한 HiPAN 하위 보행 정책이 낮은 자세로 걸음",
          "위: 삼각대 사진 3장을 빈 배경 위에 겹친 잔상 ① 멀리 → ② 호스 밑에서 숙임 → ③ 가까이 · 아래: 같은 코스의 루돌프 머리 카메라 (같은 순간 아님) · "
          "자율 항법이 스스로 숙인 장면은 별도 그림 (r1_demo_headcam_creep)")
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
    for i, ((_, lab), t) in enumerate(zip(ORDER, HEAD)):
        img = frame_at(t)
        ih = w * 16 / 13 * img.shape[0] / img.shape[1]
        ax2 = fig.add_axes([0.04 + i * (w + 0.025), 0.06, w, ih])
        ax2.imshow(img)
        ax2.set_xticks([])
        ax2.set_yticks([])
        crouch = i == 1
        for s in ax2.spines.values():
            s.set_color(COL if crouch else "#c9ced6")
            s.set_linewidth(2 if crouch else 1)
        fig.text(0.04 + i * (w + 0.025), 0.065 + ih + 0.006, f"{'①②③'[i]} 같은 코스의 루돌프 시점 (demo1 {t:.0f} s)",
                 fontsize=12.5,
                 weight="bold", color=COL if crouch else INK, va="bottom")
    note(fig, f"삼각대 사진: 원본 {W}×{H} (검은 띠만 잘라 냄, 업스케일 없음), 빈 배경 사진과의 색 차이로 로봇만 오려 겹침 (② 숙인 모습을 맨 위에 그림) · "
              "사람이 리모컨으로 몸 높이 명령을 줌\n"
              "이 구간 하위 보행 로그의 숙임 높이 0.11–0.20 m (평소 0.30 m) · 사진 촬영 시각을 몰라 사진별 높이는 표시하지 않음", y=0.008)
    save(fig, "r1_afterimage_creep.png")


if __name__ == "__main__":
    main()
