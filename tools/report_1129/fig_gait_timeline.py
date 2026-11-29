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
    (10, "real", "시뮬 진행 중간 발표", "ok"),
    (13, "real", "Go2 EDU 도착", "ok"),
    (22, "real", "XT16 + D435i 장착,\nFAST-LIO2 3D 지도", "ok"),
    (24, "plan", "연구 방향 확정: 제보 기반\n수색 + 숙여 통과", "ok"),
    (25, "sim", "HiPAN 하위 보행\nteacher (높이 0.12–0.36 m)", "ok"),
    (26, "real", "하위 보행 zero-shot 실로봇,\ndepth 항법 7회 중 4회 도착", "ok"),
    (26, "sim", "단서 확률 지도,\n2D 수색 시뮬 120 건물", "ok"),
    (27, "sim", "VLM 파서 LoRA 미세조정\n(모든 필드 46 → 85 %)", "ok"),
    (27, "real", "수색 노드: 텍스트 단서 →\n/goal_pose (녹화 재생)", "ok"),
    (28, "sim", "보행 v4–v6 미세조정", "ok"),
    (29, "real", "PGO + 2.5D 지형, 복도 자율탐사,\nNX 파서 2.35 s", "ok"),
    (29, "sim", "순회경로 탐사, v7 학습 시작", "run"),
]
NEXT = [("real", "중간보고 시연: SLAM + 목표 + 숙여 통과"), ("real", "실로봇 낮은 틈 통과 · 단서 수색 실행"),
        ("sim", "v7 → student 재증류, 항법 재학습 (실측 depth·지연)"), ("plan", "머리 카메라 사람·장소 인식 연결, 음성 단서")]


def timeline():
    fig = plt.figure(figsize=(16, 9))
    title(fig, "진행 일정과 마일스톤 (2026년 11월)", "실로봇 · 시뮬레이션·학습 · 연구 설계 세 갈래 · 2026-11-29 기준")
    ax = fig.add_axes([0.04, 0.16, 0.7, 0.66])
    lanes = {"real": (2.0, "실로봇", NODE["nav"]), "sim": (1.0, "시뮬·학습", LOW), "plan": (0.0, "연구 설계", NODE["parse"])}
    ax.set_xlim(8.5, 30.5)
    ax.set_ylim(-0.8, 2.9)
    for k, (yy, name, col) in lanes.items():
        ax.axhline(yy, color=col, lw=2, alpha=0.25, zorder=0)
        ax.text(8.6, yy + 0.33, name, fontsize=12, weight="bold", color=col, va="center")
    ax.set_yticks([])
    ax.set_xticks(range(9, 31), [str(d) for d in range(9, 31)], fontsize=9.5)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("11월 (일)")
    used = {}
    for d, lane, txt, st in EVENTS:
        yy, _, col = lanes[lane]
        k = used.get((lane, d), 0)
        used[(lane, d)] = k + 1
        ax.scatter(d, yy, s=80, c=col if st == "ok" else "white", edgecolors=col, linewidths=2, zorder=5)
        off = -0.22 - 0.42 * k if lane != "real" or d not in (26, 29) else -0.22
        side = 1 if (list(lanes).index(lane) + k) % 2 == 0 else -1
        ty = yy + (0.18 if side > 0 else -0.18)
        ax.annotate(txt, (d, yy), (d, ty), fontsize=9.3, ha="center", va="bottom" if side > 0 else "top", color=INK,
                    linespacing=1.3)
    ax.axvline(29.5, color="#c9ced6", ls="--", lw=1)
    ax.text(29.6, 2.75, "오늘", fontsize=9.5, color=MUTED)
    # next steps panel
    fig.text(0.77, 0.8, "다음 단계", fontsize=15, weight="bold", color=INK, va="top")
    y = 0.73
    for lane, txt in NEXT:
        col = lanes[lane][2]
        fig.text(0.77, y, "■", fontsize=11, color=col, va="top")
        fig.text(0.785, y, txt, fontsize=11.5, color=INK, va="top", wrap=True)
        y -= 0.075
    fig.text(0.77, y - 0.03, "● 완료  ○ 진행 중", fontsize=10, color=MUTED, va="top")
    note(fig, "날짜는 저장소 기록·시험 기록 기준 (일부 11-28 작업은 11-29 커밋에 포함)")
    save(fig, "r5_timeline.png")


if __name__ == "__main__":
    gait_table()
    timeline()
