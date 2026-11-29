"""Report item 5: low-level gait versions v3 -> v7 (one change per fine-tune, sim gait metrics) and the project timeline.

    python3 tools/report_1129/fig_gait_timeline.py
Gait metrics: sim/results/hipan_low/gait2/v{3,4,5,6}_teacher[_rough].json (64 robots per cell, heights 0.12-0.36 m,
forward / side / stand / turn / turn_r). What each version changes: sim/go2_lab/hipan_low.py (HipanLowV*EnvCfg).
Timeline: README / sim README / git history / test notes.
"""
import json

import numpy as np
from matplotlib.patches import FancyBboxPatch

from style import INK, MUTED, NODE, ROOT, STATUS, note, plt, save, title

G = ROOT / "sim/results/hipan_low/gait2"
LOW = NODE["low"]


def load(v, rough=False):
    p = G / f"{v}_teacher{'_rough' if rough else ''}.json"
    return json.loads(p.read_text())["rows"] if p.exists() else None


def metrics(v):
    R = load(v)
    Rr = load(v, True)
    turn = [r for r in R if r["cmd"] in ("turn", "turn_r") and r["height_cmd"] == 0.36]
    return dict(
        planted=100 * max(max(r["planted_long"]) for r in turn),         # worst foot planted > 0.4 s while turning
        slip=np.mean([r["slip"] for r in R if r["slip"] is not None]),
        track=100 * np.mean([r["track"] for r in R if r["track"] is not None]),
        rough=None if Rr is None else 100 * np.mean([r["fell"] for r in Rr]))


VERS = [
    ("v3", "실로봇 첫 시험 문제 보강", "발 접촉 입력 제거, 정지 중 흔들림 벌점,\n공중 시간·미끄러짐 보상, 모터 게인 ±25 %",
     "회전·옆걸음 때 발을 끎, 서서 흔들림", "v3c 실로봇 시험", "ok"),
    ("v4", "낮은 자세에서 공중 시간 보상 끔", "몸 높이 0.20 m 아래에서 공중 시간 보상을\n서서히 0으로",
     "v3가 0.12 m 계단에서 더 넘어짐 (13 vs 4 %)", "v4c", "ok"),
    ("v5", "오래 딛고 있는 발 벌점", "움직이는데 한 발이 0.4 s 넘게 딛고 있으면 벌점",
     "제자리 회전 때 안쪽 앞발이 80–88 % 딛고 있음 (실로봇)", "v5c", "ok"),
    ("v6", "그 벌점 5배 (−0.3 → −1.5)", "v5는 오른쪽 회전만 고침, 왼쪽 앞발 그대로",
     "", "v6c (현재 실로봇 기본)", "ok"),
    ("v7", "뒷발 하중 균형", "뒷발이 각각 체중의 20 % 이상, 좌우 고르게",
     "v6c 서 있을 때 하중 35 / 33 / 17 / 15 %", "학습 중 (RTX 3090)", "run"),
]


def gait_table():
    fig = plt.figure(figsize=(16, 9))
    title(fig, "하위 보행 미세조정 v3 → v7: 한 번에 하나씩 고치기",
          "실로봇·시뮬에서 본 문제 하나 → 보상 하나 추가·수정 → teacher 이어 학습 → student 증류 → 실로봇 · 지표 = teacher 시뮬 평가 (64대 × 높이 4 × 명령 5)")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    cols = [(3, "버전"), (14, "바꾼 것 (한 가지)"), (58, "왜 (관찰)"), (101, "회전 중 한 발\n오래 딛기"),
            (117, "미끄러짐"), (129, "거친 지형\n넘어짐"), (142, "student · 상태")]
    for x, t in cols:
        ax.text(x, 77, t, fontsize=11.5, weight="bold", color=MUTED, va="center")
    ax.plot([3, 157], [74, 74], color="#c9ced6", lw=1)
    M = {v: metrics(v) for v, *_ in VERS if v != "v7"}
    pl_max = max(m["planted"] for m in M.values())
    y = 70
    rh = 12.2
    for v, what, how, why, stu, st in VERS:
        m = M.get(v)
        ax.add_patch(FancyBboxPatch((3, y - rh + 1.2), 154, rh - 1.4, boxstyle="round,pad=0,rounding_size=1",
                                    fc="#f3f8f4" if st == "ok" else "#fdf6e7", ec="none"))
        ax.text(5, y - rh / 2 + 0.6, v, fontsize=20, weight="bold", color=LOW if st == "ok" else STATUS["run"],
                va="center")
        ax.text(14, y - 2.8, what, fontsize=12.5, weight="bold", color=INK, va="center")
        ax.text(14, y - 7.0, how, fontsize=10, color=INK, va="center", linespacing=1.4)
        ax.text(58, y - rh / 2 + 0.6, why, fontsize=10.5, color=INK, va="center", linespacing=1.4)
        if m:
            # inline bar for the planted-foot metric (the one v5 / v6 target)
            w = 12 * m["planted"] / pl_max
            ax.add_patch(FancyBboxPatch((101, y - rh / 2 - 0.6), w, 2.4, boxstyle="round,pad=0,rounding_size=0.4",
                                        fc=LOW, ec="none"))
            ax.text(101 + w + 0.8, y - rh / 2 + 0.6, f"{m['planted']:.0f} %", fontsize=11, va="center", color=INK)
            ax.text(117, y - rh / 2 + 0.6, f"{m['slip']:.3f}", fontsize=11, va="center", color=INK)
            ax.text(129, y - rh / 2 + 0.6, "—" if m["rough"] is None else f"{m['rough']:.1f} %", fontsize=11,
                    va="center", color=INK)
        else:
            ax.text(101, y - rh / 2 + 0.6, "평가 전", fontsize=11, va="center", color=MUTED)
        ax.text(142, y - rh / 2 + 0.6, stu, fontsize=10.5, va="center", color=STATUS[st], weight="bold")
        y -= rh
    note(fig, "회전 중 한 발 오래 딛기 = 0.36 m 높이 제자리 회전(좌·우)에서 한 발이 0.4 s 넘게 딛고 있는 시간 비율의 최댓값 (낮을수록 좋음) · "
              "미끄러짐 = 딛은 발의 수평 속도 평균 (m/s) · 거친 지형 = 계단·경사·구멍 지형, 모든 높이·명령 평균 · '—' = 평가 없음",
         y=0.02)
    save(fig, "r5_gait_versions.png")


# ---------------------------------------------------------------------------------------------------------------
EVENTS = [  # (day in November, lane, text, status)
    (10, "plan", "시뮬 진행\n중간 발표", "ok"),
    (13, "real", "Go2 EDU\n도착", "ok"),
    (22, "real", "XT16 + D435i,\nFAST-LIO2\n3D 지도", "ok"),
    (24, "plan", "연구 방향 확정:\n제보 기반 수색\n+ 숙여 통과", "ok"),
    (25, "sim", "HiPAN 하위\n보행 teacher\n(0.12–0.36 m)", "ok"),
    (26, "real", "하위 보행\nzero-shot 걷기,\n항법 4/7 도착", "ok"),
    (26, "sim", "단서 확률 지도,\n2D 수색 시뮬", "ok"),
    (27, "sim", "파서 LoRA\n미세조정\n(46 → 85 %)", "ok"),
    (27, "real", "수색 노드:\n텍스트 단서 →\n목표점 (녹화 재생)", "ok"),
    (28, "sim", "보행 v4–v6\n미세조정", "ok"),
    (29, "real", "PGO·2.5D 지형,\n복도 자율탐사,\nNX 파서 2.35 s", "ok"),
    (29, "sim", "순회경로 탐사,\nv7 학습 중", "run"),
]
NEXT = [("real", "중간보고 시연: SLAM + 목표 + 숙여 통과"), ("real", "실로봇 낮은 틈 통과 · 단서 수색 실행"),
        ("sim", "v7 → student 재증류, 항법 재학습 (실측 depth·지연)"), ("plan", "머리 카메라 사람·장소 인식 연결, 음성 단서")]


def timeline():
    """Grid: one column per date that has events (gaps compressed), one row per lane."""
    fig = plt.figure(figsize=(16, 9))
    title(fig, "진행 일정과 마일스톤 (2026년 11월)", "실로봇 · 시뮬레이션·학습 · 연구 설계 세 갈래 · 2026-11-29 기준 · ● 완료  ○ 진행 중")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    lanes = [("real", "실로봇", NODE["nav"]), ("sim", "시뮬·학습", LOW), ("plan", "연구 설계", NODE["parse"])]
    days = sorted({d for d, *_ in EVENTS})
    x0, x1 = 16, 118
    cw = (x1 - x0) / len(days)
    ytop, lh = 74, 19
    for i, d in enumerate(days):
        cx = x0 + (i + 0.5) * cw
        ax.text(cx, ytop + 3, f"11/{d}", fontsize=12, weight="bold", color=INK, ha="center", va="center")
        if i and d - days[i - 1] > 1:
            ax.text(x0 + i * cw, ytop + 3, "⋯", fontsize=12, color=MUTED, ha="center", va="center")
    ax.plot([x0, x1], [ytop + 0.8, ytop + 0.8], color="#9aa3ad", lw=1.2)
    for j, (k, name, col) in enumerate(lanes):
        yc = ytop - (j + 0.5) * lh
        ax.text(3, yc, name, fontsize=13, weight="bold", color=col, va="center")
        ax.plot([x0, x1], [yc, yc], color=col, lw=2, alpha=0.18, zorder=0)
        for i, d in enumerate(days):
            ev = [(t, st) for dd, ln, t, st in EVENTS if dd == d and ln == k]
            if not ev:
                continue
            cx = x0 + (i + 0.5) * cw
            for q, (t, st) in enumerate(ev):
                yy = yc + (len(ev) - 1) * 4.2 - q * 8.4
                ax.add_patch(FancyBboxPatch((cx - cw / 2 + 0.4, yy - 5.2), cw - 0.8, 10.4,
                                            boxstyle="round,pad=0,rounding_size=0.8",
                                            fc="white", ec=col, lw=1.6 if st == "ok" else 1.6,
                                            ls="-" if st == "ok" else "--", zorder=3))
                ax.text(cx, yy + 3.3, "●" if st == "ok" else "○", fontsize=8, color=INK, ha="center", va="center", zorder=4)
                ax.text(cx, yy - 0.9, t, fontsize=8.6, color=INK, ha="center",
                        va="center", linespacing=1.25, zorder=4)
    # next steps
    ax.add_patch(FancyBboxPatch((122, 10), 36, 70, boxstyle="round,pad=0,rounding_size=1.2", fc="#fafbfc",
                                ec="#c9ced6", lw=1.2))
    ax.text(124.5, 76, "다음 단계", fontsize=14, weight="bold", color=INK, va="center")
    y = 69
    lc = {k: c for k, _, c in lanes}
    for lane, txt in NEXT:
        ax.text(124.5, y, "■", fontsize=11, color=lc[lane], va="top")
        ax.text(127.5, y, txt.replace(", ", ",\n").replace(" · ", " ·\n"), fontsize=10.8, color=INK, va="top",
                linespacing=1.4)
        y -= 13
    note(fig, "날짜는 저장소 기록·시험 기록 기준 (일부 11-28 작업은 11-29 커밋에 포함) · 날짜 사이 ⋯ = 생략된 기간")
    save(fig, "r5_timeline.png")


if __name__ == "__main__":
    gait_table()
    timeline()
