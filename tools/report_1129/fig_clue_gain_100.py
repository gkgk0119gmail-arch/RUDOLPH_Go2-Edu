"""Report item 3 (added): clue gain of the tour planner on 100 paired buildings, with and without the arrival spin
(H = no spin, as on the real robot), and the planner-setting sweep.

    python3 tools/report_1129/fig_clue_gain_100.py
Data: sim/results/clue/tour_clue_gain_100.log (scripts/sweep_tour_clue_gain.py, commit 83b7cc9; 95 % paired CI).
gain = time to find the clued people without clues - with clues (s), + = clues help.
"""
import re

import numpy as np

from style import BASE, CLUE, INK, MUTED, ROOT, WRONG, note, plt, save, title

LOG = ROOT / "sim/results/clue/tour_clue_gain_100.log"
LAB = {"base b.75 a1 near25": "기본 (믿음 0.75 · 넓이 몫 1 · 후보 25개)", "b0.5": "단서 믿음 0.5", "b0.9": "단서 믿음 0.9",
       "b1.0": "단서 믿음 1.0", "a0.3": "넓이 몫 a = 0.3", "a0.1": "넓이 몫 a = 0.1", "near60": "후보 묶음 60개",
       "mass25": "후보 25개를 '찾을 사람 수'로 고름", "mass25 a0.3": "  위 + 넓이 몫 0.3",
       "mass25 b0.9 a0.3": "  위 + 믿음 0.9 + 넓이 몫 0.3"}


def parse():
    out, pol, base = {}, None, {}
    for l in LOG.read_text().splitlines():
        m = re.match(r"(\w) tour-1m.*no clues base t_clued (\d+)", l)
        if m:
            pol = m[1]
            base[pol] = int(m[2])
            continue
        m = re.match(r"(.+?)\s{2,}(\d+)\s+(\d+)\s+\+?(-?\d+) \[\s*\+?(-?\d+),\s*\+?(-?\d+)\]\s+(\d+)\s+\+?(-?\d+) \[\s*\+?(-?\d+),"
                     r"\s*\+?(-?\d+)\]", l)
        if m and pol:
            g = [int(x) for x in m.groups()[1:]]
            out[(pol, m[1].strip())] = dict(none=g[0], spoken=g[1], gs=g[2:5], wrong=g[5], gw=g[6:9])
    return out, base


def forest(ax, rows, title_):
    y = np.arange(len(rows))[::-1]
    for yy, (lab, d) in zip(y, rows):
        for off, key, col, mk in ((0.17, "gs", CLUE, "o"), (-0.17, "gw", WRONG, "s")):
            g, lo, hi = d[key]
            ax.plot([lo, hi], [yy + off] * 2, color=col, lw=2.2, solid_capstyle="round")
            ax.plot(g, yy + off, mk, color=col, ms=7, mec="white", mew=1.2, zorder=5)
            ax.text(hi + 2, yy + off, f"{g:+d}", fontsize=9.5, color=col, va="center")
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y, [l for l, _ in rows], fontsize=10.5)
    ax.set_title(title_, fontsize=12.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("단서로 줄어든 시간 (초, 지목된 사람 발견) · 막대 = 95 % 구간")


def main():
    D, base = parse()
    fig = plt.figure(figsize=(16, 9))
    title(fig, "단서 효과: 30개 건물에서는 잡음에 묻혔지만, 100개 건물에서 유의",
          "순회경로 탐사 · 같은 건물끼리 짝지은 비교 (건물 100개) · ● 단서 3개   ■ 단서 3개 중 1/3 틀림 · 0보다 오른쪽 = 단서가 도움")
    ax = fig.add_axes([0.2, 0.15, 0.27, 0.62])
    rows = [("G: 도착 시 제자리 회전\n(시뮬 기본)", D[("G", "base b.75 a1 near25")]),
            ("H: 회전 없음\n(실로봇과 같은 방식)", D[("H", "base b.75 a1 near25")]),
            ("H + 넓이 몫 a = 0.1", D[("H", "a0.1")])]
    forest(ax, rows, "기본 설정에서 단서 효과")
    ax.set_xlim(-25, 95)
    ax.set_ylim(-0.6, 2.75)
    for yy, (_, d) in zip(np.arange(3)[::-1], rows):
        ax.text(-24, yy + 0.42, f"단서 없음 {d['none']} s → 단서 {d['spoken']} s · 틀림 섞임 {d['wrong']} s", fontsize=8.8,
                color=MUTED)
    ax2 = fig.add_axes([0.69, 0.15, 0.27, 0.62])
    keys = list(LAB)
    forest(ax2, [(LAB[k], D[("H", k)]) for k in keys], f"H (회전 없음) 설정별 · 단서 없음 기준 {base['H']} s")
    ax2.set_xlim(-40, 95)
    fig.text(0.012, 0.84, "왜 30개 건물에서는 안 보였나: H의 단서 효과(+19 s)가 건물 간 흩어짐보다 작아서, 30개로는 구간이 0을 넘지 못함. "
                          "100개로 늘리자 구간이 [+3, +33]으로 0보다 위",
             fontsize=11, color=INK)
    note(fig, "넓이 몫 a = 단서 없는 사람이 아직 안 본 넓은 곳에 있을 기대치의 가중치 (작을수록 단서 쪽으로 감) · 믿음 = 단서를 믿는 정도 (틀린 단서인지 로봇은 모름) · "
              "원자료: sim/results/clue/tour_clue_gain_100.log (scripts/sweep_tour_clue_gain.py)")
    save(fig, "r3_clue_gain_100_buildings.png")


if __name__ == "__main__":
    main()
