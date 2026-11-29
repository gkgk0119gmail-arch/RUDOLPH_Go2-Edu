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
from style import INK, NODE, OUT, ROOT, note, plt, save, title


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
    A[1] = masks_for([fr[1]], bg, thresh=26, min_area_frac=0.002, keep=1, feather=1.2)[0]   # crouch: crisp, opaque
    A[1] = np.clip(A[1] * 1.4, 0, 1)
    alphas = [0.45, 1.0, 0.45]                         # before / after translucent, the crouch fully opaque
    # path band on the floor, drawn into the background layer so every robot sits on top of it
    Hh, Ww = bg.shape[:2]
    foot = [track_point(a, "bottom") for a in A]
    xy = np.array([p for p in foot if p is not None])
    xs = np.linspace(0, 1, 60)
    seg = np.concatenate([np.outer(1 - xs, xy[i]) + np.outer(xs, xy[i + 1]) for i in range(len(xy) - 1)])
    k = 9
    seg = np.stack([np.convolve(np.pad(seg[:, j], k // 2, mode="edge"), np.ones(k) / k, mode="valid") for j in (0, 1)], 1)
    band = bg.copy()
    thick = int(Ww * 0.028)                            # about a leg's width in this photo
    cv2.polylines(band, [seg.astype(np.int32).reshape(-1, 1, 2)], False, (200, 120, 40), thick, cv2.LINE_AA)
    tip, d = seg[-1], seg[-1] - seg[-8]
    d = d / max(np.linalg.norm(d), 1e-6)
    nrm = np.array([-d[1], d[0]])
    tri = np.array([tip + d * thick * 0.9, tip + nrm * thick * 0.75, tip - nrm * thick * 0.75]).astype(np.int32)
    cv2.fillConvexPoly(band, tri, (200, 120, 40), cv2.LINE_AA)
    tinted = cv2.addWeighted(band, 0.3, bg, 0.7, 0)
    hose = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY) < 80   # dark duct hose in front: keep it unpainted (band passes behind)
    hose = cv2.morphologyEx(hose.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)
    out = np.where(hose[..., None], bg, tinted).astype(np.float32)
    for k in (0, 2, 1):                                # the crouched pose (2) last, on top, so the low posture shows
        a, f, al = A[k], fr[k], alphas[k]
        out = out * (1 - a[..., None] * al) + f.astype(np.float32) * a[..., None] * al
    comp = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2RGB)
    boxes = []
    for a in A:                                        # robot bounding boxes, for the small labels beside them
        ys_, xs_ = np.nonzero(a > 0.5)
        boxes.append((xs_.min(), ys_.min(), xs_.max(), ys_.max()))

    H, W = comp.shape[:2]
    # main photo alone, full resolution: clean (band only) and with the ①②③ labels
    cv2.imwrite(str(OUT / "r1_afterimage_main.png"), cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
    fm = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    am = fm.add_axes([0, 0, 1, 1])
    am.imshow(comp)
    am.axis("off")
    for i, (bx0, by0, bx1, by1) in enumerate(boxes):
        am.text(bx0 + (bx1 - bx0) * 0.1, by0 - H * 0.035, "①②③"[i], fontsize=28, color="#2c3e50", ha="center",
                va="center", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.6))
    fm.savefig(OUT / "r1_afterimage_main_numbered.png", dpi=100)
    plt.close(fm)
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
    for i, (bx0, by0, bx1, by1) in enumerate(boxes):  # small number in free space just above-left of each robot
        ax.text(bx0 + (bx1 - bx0) * 0.1, by0 - H * 0.035, "①②③"[i], fontsize=11, color="#2c3e50", ha="center",
                va="center", zorder=6, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.6))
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
