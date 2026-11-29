"""Report item 5: head-camera person detection baseline (COCO YOLO11, 2026-11-29).

    python3 tools/report_1129/fig_cv.py
Numbers: docs/cv_person_baseline_1129.md (table parsed). Images: docs/images/cv_1129/*.jpg (3x2 grids of overlay
frames; one tile each is shown). Scope: standing people within 2 m, 3 clips only.
"""
import re

import numpy as np
from PIL import Image

from style import BASE, INK, MUTED, NODE, ROOT, note, plt, save, title

C = NODE["percep"]
MD = ROOT / "docs/cv_person_baseline_1129.md"
IMG = ROOT / "docs/images/cv_1129"


def table():
    rows = []
    for l in MD.read_text().splitlines():
        m = re.match(r"\|\s*(yolo11\w)@(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(\d+) %\s*\|\s*(\d+)\s*\|", l)
        if m:
            rows.append(dict(model=m[1], inp=int(m[2]), r25=float(m[3]), r50=float(m[4]), multi=int(m[5]),
                             ms=int(m[6])))
    return rows


def tile(name, k=0):
    im = Image.open(IMG / name).convert("RGB")
    w, h = im.size[0] // 3, im.size[1] // 2
    r, c = divmod(k, 3)
    return im.crop((c * w, r * h, (c + 1) * w, (r + 1) * h))


def main():
    T = table()
    fig = plt.figure(figsize=(16, 9))
    title(fig, "머리 카메라 사람 인식: 기성 COCO 검출기(YOLO11) 기준 성능",
          "Go2 머리 RGB 카메라 녹화 3개 클립, 클립당 49 프레임 (5 fps) · 정답 = '사람 있음'뿐이라 지표는 사람 상자가 1개 이상 나온 프레임 비율 · 연구실 RTX 5090")
    fig.text(0.012, 0.865, "측정 범위: 서 있는 사람, 2 m 이내, 3개 클립만. 오탐률과 어려운 조건(누운·앉은 자세, 3 m 이상, 가림, 어두움, 걷는 중 흔들림)은 미측정",
             fontsize=11.5, color="#8a4b00", weight="bold",
             bbox=dict(boxstyle="round,pad=0.4", fc="#fff6e0", ec="#e0b65a"))
    ex = [("s640_1m_cut.jpg", 0, "1 m: 상반신이 잘리고 다리만 보여도\n찾음 (s@640, conf 0.9 이상)"),
          ("n640_2m_falsebox.jpg", 0, "2 m: 가장 작은 모델(n@640)은 오른쪽\n가구에 오탐 상자 (conf 0.22–0.41)"),
          ("x1280_close_legs.jpg", 3, "바로 앞: 1280 입력은 다리를 하나씩\n따로 잡아 상자 2개 (x@1280)")]
    for i, (f, k, cap) in enumerate(ex):
        ax = fig.add_axes([0.015 + i * 0.205, 0.585, 0.195, 0.2])
        ax.imshow(tile(f, k))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#c9ced6")
        fig.text(0.015 + i * 0.205, 0.57, cap, fontsize=10, color=INK, va="top", linespacing=1.4)
    # bars: frames with >= 2 boxes (the only metric that differs), recall at conf 0.5, ms/frame
    labs = [f"{r['model'][-1]}@{r['inp']}" for r in T]
    x = np.arange(len(T))
    cols = [C if r["inp"] == 640 else "#7fb3bd" for r in T]
    specs = [("conf 0.5 재현율 (%)", [100 * r["r50"] for r in T], (80, 102), "{:.0f}"),
             ("상자 2개 이상 프레임 (%)", [r["multi"] for r in T], (0, 75), "{:.0f}"),
             ("5090 처리 시간 (ms/프레임)", [r["ms"] for r in T], (0, 18), "{:.0f}")]
    for k, (t, v, yl, fmt) in enumerate(specs):
        ax = fig.add_axes([0.66, 0.66 - k * 0.255, 0.32, 0.17])
        bs = ax.bar(x, v, 0.68, color=cols)
        for b_, vv in zip(bs, v):
            ax.text(b_.get_x() + b_.get_width() / 2, vv + (yl[1] - yl[0]) * 0.02, fmt.format(vv), ha="center",
                    va="bottom", fontsize=8.8)
        ax.set_ylim(*yl)
        ax.set_title(t, fontsize=11.5)
        ax.set_xticks(x, labs if k == 2 else [], fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.text(0.66, 0.065, "모델 크기 n < s < m < x · 진한 색 = 입력 640, 연한 색 = 1280", fontsize=9.5, color=MUTED)
    fig.text(0.015, 0.3, "지금까지의 판단", fontsize=13, weight="bold", color=INK)
    for j, s in enumerate(["• 이 조건에서는 COCO 모델로 충분: 640 입력, s 이상이면 재현율 100 %, 오탐 상자 거의 없음",
                           "• 1280 입력은 이득 없음 (가까우면 오히려 상자가 쪼개짐)",
                           "• 다음 촬영: 사람 없는 장면(오탐률), 누운·앉은 자세, 3 m 이상, 가림, 어두운 곳 (tools/panel/shot_list.txt)",
                           "• 연결: 검출 = 요구조자 발견 → ③ 수색 노드의 확률 지도에서 그 칸 처리 (지금은 사람이 rviz 클릭으로 알림)"]):
        fig.text(0.015, 0.255 - j * 0.045, s, fontsize=11, color=INK)
    note(fig, "원자료: docs/cv_person_baseline_1129.md, cv/results/baseline_1129/ (python -m cv.eval_baseline, ultralytics 8.4)")
    save(fig, "r5_person_detection.png")


if __name__ == "__main__":
    main()
