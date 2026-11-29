"""Report item 1 (before the tripod photos arrive): the 11-29 demo from the robot's own view - head-camera frames while
it crawls under the duct-hose arch, the D435i depth the nav student saw, and the commanded body height.

    python3 tools/report_1129/fig_demo_creep.py
Inputs: cv/data/demo_1129/demo.mp4 (head camera, not in git), deploy/logs/demo_1129/nav_20261129_215525.npz.
Sync: video creation_time 21:54:26 = recording start; the remaining offset (video clock vs log clock, ~3.6 s) is set by
matching the motion onset (frame difference jumps at 49.8 s in the video; robot speed jumps at 53.4 s on the nominal
clock). Uncertainty about +-0.3 s.
"""
import datetime

import cv2
import numpy as np

from style import INK, MUTED, NODE, ROOT, note, plt, save, title

VID = ROOT / "cv/data/demo_1129/demo.mp4"
LOG = ROOT / "deploy/logs/demo_1129/nav_20261129_215525.npz"
T_VID0 = datetime.datetime(2026, 11, 29, 21, 54, 26).timestamp()
OFFSET = -3.6                      # video time = (log epoch - T_VID0) + OFFSET
SHOTS = [49.2, 50.4, 51.2, 51.8, 52.6, 54.2]


def frame_at(t):
    cap = cv2.VideoCapture(str(VID))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def main():
    d = np.load(LOG, allow_pickle=True)
    tv = d["t"] - T_VID0 + OFFSET
    h = d["cmd"][:, 3]
    vx = d["cmd"][:, 0]
    fig = plt.figure(figsize=(16, 9))
    title(fig, "시연 (11-29 21:55): 로봇이 직접 본 '숙여 지나가기'",
          "위: Go2 머리 카메라 · 가운데: 같은 순간 항법 student가 받은 D435i depth (64×112) · 아래: student가 낸 몸 높이 명령 · 덕트 호스 아치")
    n = len(SHOTS)
    w = 0.155
    for i, t in enumerate(SHOTS):
        x = 0.02 + i * (w + 0.006)
        ax = fig.add_axes([x, 0.6, w, 0.27])
        ax.imshow(frame_at(t))
        ax.set_xticks([])
        ax.set_yticks([])
        k = int(np.argmin(np.abs(tv - t)))
        ax.set_title(f"{t - SHOTS[0]:.1f} s · 높이 {h[k]:.2f} m", fontsize=11,
                     color=NODE["nav"] if h[k] < 0.22 else INK, loc="center")
        for s in ax.spines.values():
            s.set_color(NODE["nav"] if h[k] < 0.22 else "#c9ced6")
            s.set_linewidth(2 if h[k] < 0.22 else 1)
        ax2 = fig.add_axes([x + w * 0.12, 0.43, w * 0.76, 0.14])
        ax2.imshow(d["depth"][k], cmap="inferno_r", vmin=0, vmax=255)
        ax2.set_xticks([])
        ax2.set_yticks([])
    fig.text(0.02, 0.585, "depth (가까울수록 밝음, 검정 = 4 m 이상 또는 빈 픽셀)", fontsize=9, color=MUTED)
    ax = fig.add_axes([0.06, 0.1, 0.9, 0.26])
    ax.axhspan(0.0, 0.22, color=NODE["nav"], alpha=0.08)
    ax.plot(tv - SHOTS[0], h, color=NODE["nav"], lw=2.4, label="몸 높이 명령 h (m)")
    ax.axhline(0.28, color=MUTED, lw=1, ls="--")
    ax.text(tv[-1] - SHOTS[0] + 0.1, 0.28, "평소 0.28", fontsize=9.5, color=MUTED, va="center")
    for t in SHOTS:
        ax.axvline(t - SHOTS[0], color="#c9ced6", lw=1, zorder=0)
    ax.set_ylim(0.12, 0.32)
    ax.set_xlim(tv[0] - SHOTS[0], tv[-1] - SHOTS[0] + 0.8)
    ax.set_ylabel("몸 높이 (m)")
    ax.set_xlabel("시간 (s, 첫 컷 기준)")
    k0 = int(np.argmin(h))
    ax.annotate(f"최저 {h[k0]:.2f} m", (tv[k0] - SHOTS[0], h[k0]), (tv[k0] - SHOTS[0] + 1.2, 0.145), fontsize=10.5,
                color=NODE["nav"], arrowprops=dict(arrowstyle="-", color=NODE["nav"]))
    ax.text(tv[0] - SHOTS[0] + 0.1, 0.205, "숙임 구간 (h < 0.22 m)", fontsize=9.5, color=NODE["nav"])
    axv = ax.twinx() if False else None  # one measure per axis: speed is shown as text, not a second scale
    vmax = vx.max()
    note(fig, f"영상(머리 카메라, 약 14 fps)과 항법 로그는 움직이기 시작한 순간으로 맞춤 (오차 약 ±0.3 s) · 명령 속도 최대 {vmax:.2f} m/s · "
              "이 장면은 영상 49–55 s, 로그 nav_20261129_215525 · 삼각대 사진·RViz 녹화가 오면 잔상 합성 그림을 추가")
    save(fig, "r1_demo_headcam_creep.png")


if __name__ == "__main__":
    main()
