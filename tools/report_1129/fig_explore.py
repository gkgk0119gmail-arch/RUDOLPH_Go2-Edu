"""Report item 3: coverage exploration vs clue-guided search on 2D virtual buildings.

    python3 tools/report_1129/run_explore.py     # once: data (30 buildings, CPU, ~10 min)
    python3 tools/report_1129/fig_explore.py     # figures + GIF
Policies (sim/scripts/compare_explore_policies.py): A rate-1m = old goal choice re-planned every 1 m, B rate-5m = old
score, G tour-1m = frontier tour (current). Clues: none / spoken (3 clues) / wrong (3 clues, each wrong w.p. 1/3).
The no-spin condition (H) is deliberately not drawn (its clue effect is being re-checked).
"""
import json
import sys

import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from style import BASE, CLUE, INK, MUTED, OUT, ROOT, WRONG, note, plt, save, title

sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "sim/scripts"))
import compare_explore_policies as CE  # noqa: E402
from clue import search2d as S2  # noqa: E402

D = json.loads((OUT / "data/explore_runs.json").read_text())
CELL = D["cell"]
RUNS = {(r["seed"], r["policy"], r["cond"]): r for r in D["runs"]}
SEEDS = sorted({r["seed"] for r in D["runs"]})
COND = [("none", "단서 없음 (자율탐사)", BASE), ("spoken", "단서 3개", CLUE), ("wrong", "단서 3개, 1/3 틀림", WRONG)]
POL = {"A rate-1m": "기존: 1 m마다 재계획", "B rate-5m": "기존 점수 (5 m마다)", "G tour-1m": "순회경로 (현재)"}
TRACK_SEED, TURN_SEED = 15, 12
CLUE_COL = ["#d9730d", "#9c4dcc", "#1f8a70"]


def draw_building(ax, b, known=None, searched=None):
    H, W = b.grid.shape
    img = np.ones((H, W, 3))
    if known is None:
        img[b.grid == S2.OCC] = (0.28, 0.30, 0.33)
    else:
        img[b.grid == S2.OCC] = (0.86, 0.87, 0.89)
        img[(known == S2.UNK) & (b.grid == S2.FREE)] = (0.93, 0.93, 0.94)
        img[searched & (b.grid == S2.FREE)] = (0.86, 0.95, 0.86)
        img[known == S2.OCC] = (0.2, 0.2, 0.22)
    ax.imshow(img, extent=(0, W * CELL, H * CELL, 0), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw_people(ax, b, found, t=None, fs=9):
    clued = {c["victim"]: (k, c) for k, c in enumerate(b.clues)}
    for i, (y, x) in enumerate(b.victims):
        f = found[i]
        done = f is not None and (t is None or f <= t)
        ax.scatter(x * CELL, y * CELL, marker="o" if done else "X", s=95, c="#2e8b47" if done else "#d62728",
                   edgecolors="white", linewidths=1.2, zorder=6)
        if i in clued:
            k, c = clued[i]
            ax.text(x * CELL, y * CELL - 1.0, f"단서{k + 1}" + ("✗" if c.get("wrong") else ""), color=CLUE_COL[k],
                    fontsize=fs, weight="bold", ha="center", zorder=7)


def draw_track(ax, traj, t_max=None, cmap="viridis", lw=2.2, tmax_col=None):
    tr = np.array([(t, y, x) for t, y, x in traj if t_max is None or t <= t_max])
    if len(tr) < 2:
        return None
    pts = np.c_[tr[:, 2] * CELL, tr[:, 1] * CELL]
    seg = np.stack([pts[:-1], pts[1:]], 1)
    lc = LineCollection(seg, cmap=cmap, lw=lw, zorder=4)
    lc.set_array(tr[1:, 0])
    lc.set_clim(0, tmax_col or tr[-1, 0])
    ax.add_collection(lc)
    ax.scatter(*pts[-1], marker="o", s=60, c="white", edgecolors="k", zorder=7)
    return lc


def clue_marks(ax, b):
    sy, sx = b.start
    ax.scatter(sx * CELL, sy * CELL, marker="s", s=80, c="white", edgecolors="k", zorder=7)
    ax.text(sx * CELL, sy * CELL + 1.6, "출발·제보", fontsize=9, ha="center", color=INK, zorder=7)


# ------------------------------------------------------------------------------------------ 1. tracks, 3 conditions
def tracks():
    fig = plt.figure(figsize=(16, 9))
    title(fig, "같은 건물, 같은 탐사 방식(순회경로) — 단서에 따라 경로가 바뀐다",
          f"대표 예시 1개 건물 (시드 {TRACK_SEED}, 단서 효과가 큰 편) · 30개 건물 평균은 276 / 228 / 240 초 (r3_find_curves_bars 참고) · 선 색 = 시간 · ● 찾음 ✕ 못 찾음 · 단서✗ = 틀린 단서")
    lc = None
    for i, (cond, name, col) in enumerate(COND):
        r = RUNS[(TRACK_SEED, "G tour-1m", cond)]
        b = S2.make_building(TRACK_SEED, **(CE.CLUES[cond] or {}))
        x0 = 0.012 + i * 0.33
        ax = fig.add_axes([x0, 0.5, 0.315, 0.32])
        draw_building(ax, b)
        lc = draw_track(ax, r["traj"], tmax_col=500) or lc
        draw_people(ax, b, r["found"], fs=9)
        clue_marks(ax, b)
        fig.text(x0 + 0.005, 0.44, name, fontsize=16, weight="bold", color=col)
        fig.text(x0 + 0.005, 0.385, f"지목된 3명 발견  {r['t_clued']:.0f} 초", fontsize=14, color=INK)
        fig.text(x0 + 0.005, 0.34, f"전원 발견 {r['t_all']:.0f} 초 · 이동 {r['path']:.0f} m", fontsize=11.5, color=MUTED)
        if cond == "wrong":
            fig.text(x0 + 0.005, 0.3, f"틀린 단서 {sum(r['wrong'])}개 포함 (로봇은 모름)", fontsize=11, color=WRONG)
    cax = fig.add_axes([0.012, 0.17, 0.25, 0.018])
    cb = fig.colorbar(lc, cax=cax, orientation="horizontal")
    cb.set_label("경과 시간 (초)", fontsize=10)
    cb.outline.set_visible(False)
    note(fig, "세 조건 모두 같은 6명이 같은 자리에 있음 (단서 없음 조건의 단서 라벨은 비교용). "
              "로봇: LiDAR 10 m로 지도, 카메라 앞 90° 4 m로 수색, 목표 도착 시 제자리 한 바퀴 · 원자료 docs/images/report_1129/data/explore_runs.json")
    save(fig, "r3_tracks_clue_conditions.png")


# ------------------------------------------------------------------------------------------ 2. curves + bars
def curve(policy, cond, who):
    ts = np.arange(0, 901, 5)
    cs = []
    for s in SEEDS:
        r = RUNS[(s, policy, cond)]
        idx = r["clued"] if who == "clued" else range(len(r["found"]))
        f = [r["found"][i] for i in idx]
        cs.append([np.mean([x is not None and x <= t for x in f]) for t in ts])
    return ts, 100 * np.mean(cs, 0)


def ci(v):
    v = np.asarray(v, float)
    return 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def curves_bars():
    fig = plt.figure(figsize=(16, 9))
    title(fig, "자율탐사 vs 단서 기반 탐사: 30개 건물 평균",
          "2D 가상 건물 30개, 같은 건물끼리 비교 · 단서 3개는 제보 문장 말투 수준 (방향 45° 단위, 거리 ±15 %) · 틀린 단서는 로봇이 모른 채 똑같이 믿음 (0.75)")
    ax = fig.add_axes([0.05, 0.12, 0.42, 0.68])
    for cond, name, col in COND:
        ts, c = curve("G tour-1m", cond, "clued")
        ax.plot(ts, c, color=col, lw=2.4, label=name)
        t50 = ts[np.argmax(c >= 50)]
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 102)
    ax.set_xlabel("경과 시간 (초)")
    ax.set_ylabel("지목된 사람 중 찾은 비율 (%)")
    ax.set_title("시간에 따른 누적 발견 (순회경로, 단서로 지목된 3명)")
    ax.legend(loc="lower right", fontsize=11)
    lab = []
    for cond, name, col in COND:      # direct labels at 300 s, spread apart, right of the guide line
        ts, c = curve("G tour-1m", cond, "clued")
        lab.append([c[ts == 300][0], col])
    lab.sort(key=lambda q: -q[0])
    ys = [lab[0][0] + 3]
    for k in range(1, len(lab)):
        ys.append(min(lab[k][0] + 3, ys[-1] - 4.5))
    for (v, col), y in zip(lab, ys):
        ax.text(306, y, f"{v:.0f} %", color=col, fontsize=10.5, va="center", ha="left", weight="bold")
    ax.text(300, 3, " 300 초", color=MUTED, fontsize=9.5)
    ax.axvline(300, color="#c9ced6", lw=1, ls="--", zorder=0)

    ax2 = fig.add_axes([0.56, 0.12, 0.42, 0.68])
    pols = ["B rate-5m", "G tour-1m"]
    w = 0.26
    for j, (cond, name, col) in enumerate(COND):
        m = [np.mean([RUNS[(s, p, cond)]["t_clued"] for s in SEEDS]) for p in pols]
        e = [ci([RUNS[(s, p, cond)]["t_clued"] for s in SEEDS]) for p in pols]
        x = np.arange(len(pols)) + (j - 1) * (w + 0.02)
        bs = ax2.bar(x, m, w, color=col, label=name, yerr=e, error_kw=dict(ecolor="#5b636e", lw=1.2, capsize=4))
        for r_, v in zip(bs, m):
            ax2.text(r_.get_x() + r_.get_width() / 2, 12, f"{v:.0f}", ha="center", va="bottom", fontsize=11,
                     color="white", weight="bold")
    ax2.set_xticks(range(len(pols)), [POL[p] for p in pols], fontsize=12)
    ax2.set_ylabel("지목된 3명을 모두 찾은 시간 (초, 낮을수록 좋음)")
    ax2.set_title("탐사 방식 × 단서 조건 (평균, 막대 = 95 % 구간)")
    ax2.grid(axis="x", visible=False)
    ax2.set_ylim(0, 520)
    g = {c: np.mean([RUNS[(s, "G tour-1m", c)]["t_clued"] for s in SEEDS]) for c, _, _ in COND}
    ax2.annotate(f"단서로 −{g['none'] - g['spoken']:.0f} 초\n틀린 단서 섞여도 −{g['none'] - g['wrong']:.0f} 초",
                 xy=(1, g["spoken"] + 30), xytext=(1.25, 430), fontsize=11, color=CLUE, ha="center",
                 arrowprops=dict(arrowstyle="-", color=CLUE, lw=1))
    note(fig, "못 찾으면 900 초로 계산 · 순회경로: 경계 후보를 2 m 단위로 묶어 '찾을 사람 수 × 도착 시간' 합이 최소인 순서로 방문, 도착·발견·막힘 때만 재계획 · "
              "제자리 회전 없는 조건(H)의 단서 효과는 재검증 중이라 제외")
    save(fig, "r3_find_curves_bars.png")


# ------------------------------------------------------------------------------------------ 3. back-and-forth
def turnbacks():
    fig = plt.figure(figsize=(16, 9))
    title(fig, "'왔다 갔다' 문제: 1 m마다 목표를 다시 고르던 방식 vs 순회경로",
          f"단서 없는 자율탐사 · 위: 같은 건물(시드 {TURN_SEED})의 실제 경로 · 아래: 30개 건물 평균(막대)과 중앙값(◆) · 실로봇 11-29 복도 주행에서 본 현상을 시뮬로 재현")
    b = S2.make_building(TURN_SEED)
    for i, (p, col) in enumerate((("A rate-1m", BASE), ("G tour-1m", "#2e8b47"))):
        r = RUNS[(TURN_SEED, p, "none")]
        ax = fig.add_axes([0.03 + i * 0.485, 0.5, 0.46, 0.33])
        draw_building(ax, b)
        tr = np.array([(t, y, x) for t, y, x in r["traj"]])
        ax.plot(tr[:, 2] * CELL, tr[:, 1] * CELL, color=col, lw=1.4, alpha=0.75, zorder=4)
        draw_people(ax, b, r["found"])
        clue_marks(ax, b)
        ax.set_title(f"{POL[p]}:  이동 {r['path']:.0f} m · 돌아서기 {r['turn']}회 · 전원 발견 "
                     + (f"{r['t_all']:.0f} 초" if r["t_all"] < 900 else "못 함 (900 초)"), fontsize=12.5, color=INK)
    metrics = [("path", "이동 거리 (m)"), ("turn", "돌아서기 (회, 135° 넘게 방향 전환)"), ("t_all", "6명 전원 발견 (초)")]
    for k, (key, lab) in enumerate(metrics):
        ax = fig.add_axes([0.06 + k * 0.33, 0.09, 0.25, 0.33])
        vals = [[RUNS[(s, p, "none")][key] for s in SEEDS] for p in ("A rate-1m", "G tour-1m")]
        m = [np.mean(v) for v in vals]
        md = [np.median(v) for v in vals]
        bs = ax.bar([0, 1], m, 0.55, color=[BASE, "#2e8b47"])
        ax.scatter([0, 1], md, marker="D", s=40, c="white", edgecolors=INK, zorder=5)
        for r_, v, q in zip(bs, m, md):
            ax.text(r_.get_x() + r_.get_width() / 2, v * 1.02, f"평균 {v:.0f}" if key != "turn" else f"평균 {v:.1f}",
                    ha="center", va="bottom", fontsize=10.5, color=INK)
            ax.text(r_.get_x() + r_.get_width() + 0.02, q, f"중앙 {q:.0f}", fontsize=9, color=MUTED, va="center")
        ax.set_xticks([0, 1], ["1 m마다 재계획", "순회경로"])
        ax.set_title(lab, fontsize=12)
        ax.set_ylim(0, max(max(m), max(md)) * 1.2)
        ax.grid(axis="x", visible=False)
    note(fig, "돌아서기 평균은 일부 건물에서 수백 회씩 제자리 왕복하는 경우가 끌어올림 (중앙값 ◆ 참고) · 전원 발견 시간은 못 찾으면 900 초 · "
              "순회경로: 도착·발견·막힘 때만 재계획, 첫 구간에 방향 전환 비용")
    save(fig, "r3_turnbacks_tour.png")


# ------------------------------------------------------------------------------------------ 4. GIF
def record(seed, cond, every=2):
    b = S2.make_building(seed, **(CE.CLUES[cond] or {}))
    beta = 0.0 if CE.CLUES[cond] is None else 0.75
    s = CE.Policy(b, "tour_1m", 1.0, beta=beta, seed=seed, early_exit=True)
    fr, n = [], [0]
    orig = s.sense

    def snap():
        heat = np.zeros(b.grid.shape)
        for w, m in (s.beliefs() if s.active else []):
            heat += w * m
        fr.append(dict(t=s.t, pos=s.pos, known=s.known.copy(), searched=s.searched.copy(), heat=heat,
                       found=list(s.found)))

    def sense(*a, **k):
        orig(*a, **k)
        n[0] += 1
        if n[0] % every == 0:
            snap()
    s.sense = sense
    s.run()
    snap()
    return b, fr


def gif(seed=TRACK_SEED):
    runs = [(c, name, col, *record(seed, c)) for c, name, col in COND[:2]]
    T = max(fr[-1]["t"] for *_, fr in runs)
    ts = np.arange(0, T + 6, 6.0)
    H, W = runs[0][3].grid.shape
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.015, 0.965, "같은 건물에서 동시에 출발: 단서 없음 vs 단서 3개 (순회경로)", fontsize=17, weight="bold", va="top")
    fig.text(0.015, 0.915, "초록 = 카메라로 찾아본 곳 · 회색 = 아직 모르는 곳 · 주황 = 단서 확률 지도 · ● 찾음 ✕ 아직", fontsize=11,
             color=MUTED, va="top")
    axs = [fig.add_axes([0.015, 0.47 - i * 0.42, 0.75, 0.36]) for i in range(2)]
    txt = [fig.text(0.78, 0.75 - i * 0.42, "", fontsize=13, va="top") for i in range(2)]
    hmax = max(f["heat"].max() for *_, fr in runs for f in fr) or 1.0
    trails = [[] for _ in runs]

    def draw(k):
        t = ts[k]
        for i, (cond, name, col, b, fr) in enumerate(runs):
            j = max([q for q, f in enumerate(fr) if f["t"] <= t] or [0])
            f = fr[j]
            ax = axs[i]
            ax.clear()
            draw_building(ax, b, f["known"], f["searched"])
            h = np.ma.masked_less(f["heat"], hmax * 0.02)
            ax.imshow(h, extent=(0, W * CELL, H * CELL, 0), cmap="Oranges", vmin=0, vmax=hmax, alpha=0.8,
                      interpolation="nearest")
            tr = [(g["pos"][1] * CELL, g["pos"][0] * CELL) for g in fr[:j + 1]]
            if len(tr) > 1:
                ax.plot(*zip(*tr), color=col if cond != "none" else "#4b5563", lw=1.6, zorder=4)
            draw_people(ax, b, f["found"], t=t, fs=8)
            y, x = f["pos"]
            ax.scatter(x * CELL, y * CELL, marker="o", s=110, c="cyan", edgecolors="k", zorder=8)
            nf = sum(v is not None and v <= t for v in f["found"])
            nc = sum(f["found"][c["victim"]] is not None and f["found"][c["victim"]] <= t for c in b.clues)
            txt[i].set_text(f"{name}\n\n{t:4.0f} 초\n찾음 {nf} / 6\n(지목된 3명 중 {nc})")
            txt[i].set_color(col if cond != "none" else INK)
        return []

    anim = FuncAnimation(fig, draw, frames=len(ts), blit=False)
    p = OUT / "r3_explore_clue_vs_none.gif"
    anim.save(p, writer=PillowWriter(fps=8))
    plt.close(fig)
    print("wrote", p.relative_to(ROOT), len(ts), "frames")


if __name__ == "__main__":
    tracks()
    curves_bars()
    turnbacks()
    if "--no-gif" not in sys.argv:
        gif()
