"""Report item 2: VLM clue parser (Qwen3-VL-8B, prompt v3f vs LoRA fine-tune) and clue -> probability map.

    python3 tools/report_1129/fig_parser.py
Numbers: sim/results/clue/parse_{8b_v3f,ft1}_pilot.summary.json (150 test sentences), sim/README.md (version history,
condition C search gains, NX timing), sim/results/clue/nx_ft1_q4_pilot30.jsonl. Map: sim/clue/belief.py on a
search2d building.
"""
import json
import sys

import numpy as np
from matplotlib.patches import FancyBboxPatch

from style import BASE, CLUE, INK, MUTED, NODE, ROOT, plt, save, title, note

sys.path.insert(0, str(ROOT / "sim"))
from clue import belief as B  # noqa: E402
from clue import search2d as S2  # noqa: E402

R = ROOT / "sim/results/clue"
P = NODE["parse"]
v3f = json.loads((R / "parse_8b_v3f_pilot.summary.json").read_text())
ft = json.loads((R / "parse_ft1_pilot.summary.json").read_text())
nx = [json.loads(l) for l in (R / "nx_ft1_q4_pilot30.jsonl").read_text().splitlines() if l.strip()]
nx_s = float(np.mean([r["s"] for r in nx]))
nx_all = 100 * float(np.mean([bool(r["all"]) for r in nx]))


# ---------------------------------------------------------------------------------------------- accuracy figure
def accuracy():
    fields = [("utterance", "말의 종류"), ("anchor", "기준"), ("direction_deg", "방향"), ("distance_m", "거리"),
              ("semantic", "경로 토큰"), ("count", "인원"), ("appearance", "인상착의"), ("mobility", "이동 여부"),
              ("certainty", "확신도")]
    fig = plt.figure(figsize=(16, 9))
    title(fig, "제보 해석기: 합성 데이터 LoRA 미세조정 전후",
          "Qwen3-VL-8B · 시험 문장 150개 (LLM이 쓴 구어, 학습 문장과 겹치지 않음) · 회색 = 긴 규칙 프롬프트 v3f, 보라 = LoRA 975스텝")
    ax = fig.add_axes([0.05, 0.13, 0.56, 0.68])
    x = np.arange(len(fields) + 1)
    a = [100 * v3f["all"][k] for k, _ in fields] + [100 * v3f["all"]["all"]]
    b = [100 * ft["all"][k] for k, _ in fields] + [100 * ft["all"]["all"]]
    w = 0.38
    ba = ax.bar(x - w / 2 - 0.01, a, w, color=BASE, label="프롬프트 v3f")
    bb = ax.bar(x + w / 2 + 0.01, b, w, color=P, label="LoRA 미세조정")
    for bars, vals in ((ba, a), (bb, b)):
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.axvspan(len(fields) - 0.5, len(fields) + 0.5, color="#f3effb", zorder=0)
    ax.set_xticks(x, [n for _, n in fields] + ["모든 필드\n일치"])
    ax.get_xticklabels()[-1].set_weight("bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("정확도 (%)")
    ax.set_title("필드별 정확도")
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.04), fontsize=11)
    ax.grid(axis="x", visible=False)

    ax2 = fig.add_axes([0.68, 0.13, 0.3, 0.68])
    lv = [("easy", "쉬움\n(정보 ≤2)"), ("medium", "보통\n(3–4)"), ("hard", "어려움\n(≥5)"), ("none", "단서 아닌 말")]
    x = np.arange(len(lv))
    a = [100 * v3f[k]["all"] for k, _ in lv]
    b = [100 * ft[k]["all"] for k, _ in lv]
    ba = ax2.bar(x - w / 2 - 0.01, a, w, color=BASE)
    bb = ax2.bar(x + w / 2 + 0.01, b, w, color=P)
    for bars, vals in ((ba, a), (bb, b)):
        for r, v in zip(bars, vals):
            ax2.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=10, color=INK)
    ax2.set_xticks(x, [f"{n}\nn={v3f[k]['n']}" for k, n in lv])
    ax2.set_ylim(0, 108)
    ax2.set_title("난이도별 '모든 필드 일치'")
    ax2.grid(axis="x", visible=False)
    note(fig, "학습: 정답 JSON을 먼저 뽑고 여러 말투로 만든 템플릿 문장 8,000개, rank 16, 2 에폭 (RTX 5090, 14분). "
              "단서 아닌 말은 학습에 없던 표현(\"무서워요\")에서 주로 틀림.  원자료: sim/results/clue/parse_{8b_v3f,ft1}_pilot.summary.json")
    save(fig, "r2_parser_accuracy.png")


# ---------------------------------------------------------------------------------------------- progress figure
def progress():
    fig = plt.figure(figsize=(16, 9))
    title(fig, "제보 해석기: 버전별 정확도 · 로봇 탑재 속도 · 수색 이득",
          "같은 시험 문장 150개 기준 '모든 필드 일치' · NX = Jetson Orin NX, llama.cpp Q4 · 수색 이득 = 단서로 지목된 3명을 찾는 시간 단축 (2D 시뮬, 건물 60개)")
    # (1) version history
    ax = fig.add_axes([0.05, 0.14, 0.38, 0.66])
    ver = [("프롬프트\n1판", 29), ("2판", 39), ("3판\n(v3f)", 46), ("LoRA\n55스텝", 63), ("LoRA\n975스텝", 85)]
    cols = [BASE] * 3 + [P] * 2
    bars = ax.bar(range(len(ver)), [v for _, v in ver], 0.62, color=cols)
    for r, (_, v) in zip(bars, ver):
        ax.text(r.get_x() + r.get_width() / 2, v + 1.2, f"{v} %", ha="center", va="bottom", fontsize=11, color=INK,
                weight="bold" if v == 85 else "normal")
    ax.set_xticks(range(len(ver)), [n for n, _ in ver])
    ax.set_ylim(0, 100)
    ax.set_ylabel("모든 필드 일치 (%)")
    ax.set_title("① 버전별 정확도 (시험 문장 150개)")
    ax.grid(axis="x", visible=False)
    ax.text(1, 55, "프롬프트만 고침", ha="center", color=MUTED, fontsize=10.5)
    ax.text(3.5, 93, "합성 데이터로 미세조정", ha="center", color=P, fontsize=10.5, weight="bold")

    # (2) NX speed / accuracy: two small charts, one measure each (no dual axis)
    ax_s = fig.add_axes([0.5, 0.52, 0.2, 0.28])
    ax_a = fig.add_axes([0.5, 0.14, 0.2, 0.28])
    lab = ["원래 Q4\n+ 프롬프트 2판", "미세조정\nQ4"]
    b1 = ax_s.barh([1, 0], [8.8, nx_s], 0.55, color=[BASE, P])
    for r, v in zip(b1, [8.8, nx_s]):
        ax_s.text(v + 0.15, r.get_y() + r.get_height() / 2, f"{v:.2f} 초", va="center", fontsize=11)
    ax_s.set_yticks([1, 0], lab)
    ax_s.set_xlim(0, 11)
    ax_s.set_title("② NX에서 단서 하나 해석 시간")
    ax_s.grid(axis="y", visible=False)
    b2 = ax_a.barh([1, 0], [37, nx_all], 0.55, color=[BASE, P])
    for r, v in zip(b2, [37, nx_all]):
        ax_a.text(v + 1.5, r.get_y() + r.get_height() / 2, f"{v:.0f} %", va="center", fontsize=11)
    ax_a.set_yticks([1, 0], lab)
    ax_a.set_xlim(0, 115)
    ax_a.set_title("③ NX 모든 필드 일치 (같은 30문장)")
    ax_a.grid(axis="y", visible=False)

    # (3) search gain in the 2D sim, parser output vs gold JSON
    ax3 = fig.add_axes([0.77, 0.14, 0.21, 0.66])
    grp = ["의미 단서\n(\"왼쪽 3번째 방\")", "방향·거리 단서\n(\"오른쪽 20 m\")"]
    vals = {"v3f": [205, 44], "LoRA": [206, 111], "정답 JSON": [233, 117]}
    colr = {"v3f": BASE, "LoRA": P, "정답 JSON": "#3b3f45"}
    w = 0.26
    for j, (k, v) in enumerate(vals.items()):
        bs = ax3.bar(np.arange(2) + (j - 1) * (w + 0.02), v, w, color=colr[k], label=k)
        for r, vv in zip(bs, v):
            ax3.text(r.get_x() + r.get_width() / 2, vv + 3, f"−{vv}", ha="center", va="bottom", fontsize=9.5)
    ax3.set_xticks(range(2), grp, fontsize=10)
    ax3.set_ylabel("지목된 사람 발견 시간 단축 (초)")
    ax3.set_title("④ 해석 결과로 수색했을 때 이득")
    ax3.legend(loc="upper right", fontsize=10)
    ax3.set_ylim(0, 270)
    ax3.grid(axis="x", visible=False)
    note(fig, "④ 방향·거리 단서: 프롬프트판은 머뭇거리는 말(\"한 10미터?\")을 낮은 확신도로 읽어 이득이 작았음 → 미세조정 후 확신도 정답 47 → 90 %, "
              "정답 JSON 이득의 95 %.  NX: 하위 보행 노드가 켜진 상태에서 제어 주기 변화 없음 (20.0 → 20.1 ms)")
    save(fig, "r2_parser_progress.png")


# ---------------------------------------------------------------------------------------------- clue -> map flow
EXAMPLES = [
    ("L063", "제 오른쪽으로 30미터 가서 안쪽 복도 들어가서\n오른쪽으로 돌면 네 번째 방, 한 명 있어요."),
    ("L028", "제 왼쪽 앞으로 20미터쯤 가면 마지막 방…\n거기 한 명 있는 것 같아요."),
    ("L092", "제 왼쪽 뒤로 10미터쯤… 한 명 있을 수도\n있어요, 잘 모르겠지만."),
]


def flow():
    recs = {}
    for l in (R / "parse_ft1_pilot.jsonl").read_text().splitlines():
        r = json.loads(l)
        recs[r["id"]] = r
    b = S2.make_building(7)
    g = b.grid
    H, W = g.shape
    # a reporter in the middle of the corridor, facing east (along it)
    yc = int(np.median(np.nonzero(g[:, W // 2] == S2.FREE)[0]))
    origin = (yc, int(round(7.0 / S2.CELL)))
    # reporter heading chosen per example so that the stated direction points east along the corridor
    FACING = {cid: np.radians(json.loads(recs[cid]["raw"])["direction_deg"]) for cid, _ in EXAMPLES}
    cell = S2.CELL

    fig = plt.figure(figsize=(16, 9))
    title(fig, "단서 문장 → JSON → 요구조자 확률 지도",
          "VLM은 말을 JSON으로 번역만 하고, 확률 지도는 코드가 만든다: 방향 부채꼴(±30°) × 거리 고리(±20 %), 확신도만큼만 믿고 나머지는 균일 분포")
    rows = len(EXAMPLES)
    for i, (cid, sent) in enumerate(EXAMPLES):
        r = recs[cid]
        y0 = 0.865 - i * 0.28
        h = 0.235
        # sentence box
        ax = fig.add_axes([0.012, y0 - h, 0.27, h])
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.02, 0.06), 0.96, 0.88, boxstyle="round,pad=0,rounding_size=0.06",
                                    transform=ax.transAxes, fc="#f7f3fd", ec="#d8cdee", lw=1.2))
        ax.text(0.07, 0.8, "제보 (시험 문장 " + cid + ")", fontsize=10, color=P, weight="bold", transform=ax.transAxes)
        ax.text(0.07, 0.5, "“" + sent + "”", fontsize=12, color=INK, va="center", transform=ax.transAxes,
                linespacing=1.6)
        # arrow 1
        fig.text(0.29, y0 - h / 2, "→", fontsize=26, color=P, ha="center", va="center")
        fig.text(0.29, y0 - h / 2 + 0.04, "LoRA 8B", fontsize=9, color=P, ha="center")
        # json box
        ax = fig.add_axes([0.305, y0 - h, 0.25, h])
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.02, 0.06), 0.96, 0.88, boxstyle="round,pad=0,rounding_size=0.06",
                                    transform=ax.transAxes, fc="#fbfbfc", ec="#c9ced6", lw=1.2))
        d = json.loads(r["raw"])
        keys = [k for k in ("anchor", "direction_deg", "distance_m", "semantic", "count", "mobility", "certainty")
                if k in d] + (["certainty"] if "certainty" not in d else [])
        lines = []
        for k in keys:
            v = d.get(k, "high")
            sv = json.dumps(v, ensure_ascii=False) if k in d else '"high"  (생략 = 기본값)'
            ln = f'{k}: {sv}'
            if len(ln) > 40 and ", " in ln:                  # wrap long token lists
                cut = ln.rfind(", ", 0, 40) + 1
                lines += [ln[:cut], "    " + ln[cut:].strip()]
            else:
                lines.append(ln)
        for j, ln in enumerate(lines):
            hl = ln.startswith(("direction", "distance", "certainty"))
            ax.text(0.07, 0.85 - j * 0.11, ln, fontsize=10.2, family=["DejaVu Sans Mono", "Noto Sans CJK JP"], va="center", transform=ax.transAxes,
                    color=INK if hl else MUTED, weight="bold" if hl else "normal")
        ax.text(0.93, 0.12, "정답과 일치" if r.get("pred") == r.get("gold") else "", fontsize=9, color="#2e8b47",
                ha="right", transform=ax.transAxes)
        fig.text(0.567, y0 - h / 2, "→", fontsize=26, color=CLUE, ha="center", va="center")
        fig.text(0.567, y0 - h / 2 + 0.04, "belief.py", fontsize=9, color=CLUE, ha="center")
        # map
        clue = dict(d)
        clue.setdefault("certainty", "high")
        facing = FACING[cid]
        p = B.clue_prior(g, cell, origin, facing, clue)
        ax = fig.add_axes([0.585, y0 - h, 0.2, h])
        img = np.where(g == S2.OCC, np.nan, p)
        ax.imshow(np.where(g == S2.OCC, 1.0, np.nan), cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
        pk = np.where(g == S2.OCC, np.nan, p * 100)           # % of the person per cell
        im = ax.imshow(pk, cmap="YlOrRd", interpolation="nearest", vmin=0, vmax=np.nanmax(pk))
        cax = fig.add_axes([0.79, y0 - h + 0.06, 0.006, h - 0.11])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7.5, length=2)
        fig.text(0.793, y0 - 0.035, "칸당\n확률 %", fontsize=7.5, color=MUTED, ha="center", va="bottom")
        ax.plot(origin[1], origin[0], "o", ms=9, mfc="cyan", mec="k", zorder=5)
        L = 4.0 / cell                      # reporter's facing, 4 m arrow
        ax.annotate("", xy=(origin[1] + L * np.cos(facing), origin[0] - L * np.sin(facing)), xytext=(origin[1], origin[0]),
                    arrowprops=dict(arrowstyle="-|>", color="#0b7285", lw=2), zorder=6)
        ax.set_xlim(-0.5, W - 0.5)
        ax.set_ylim(H - 0.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(True)
            s_.set_color("#c9ced6")
        rr = B.CERTAINTY_R[clue["certainty"]]
        # side text
        fig.text(0.845, y0 - 0.03, f"확신도 {clue['certainty']} → 믿음 r = {rr}", fontsize=11, weight="bold",
                 color=CLUE, va="top")
        expl = {
            "L063": "오른쪽 30 m 부채꼴 ×\n고리에 90 %.\n'안쪽 복도 → 오른쪽 →\n네 번째 방'은 방 라벨이\n생기면 그 방으로 모음",
            "L028": "'~것 같아요' → mid:\n60 %만 부채꼴에,\n40 %는 건물 전체에.\n'마지막 방'은 방 라벨이\n생기면 사용",
            "L092": "'잘 모르겠지만' → low:\n30 %만 부채꼴에.\n지도가 거의 고르게 퍼짐",
        }[cid]
        fig.text(0.845, y0 - 0.075, expl, fontsize=10.5, color=INK, va="top", linespacing=1.55)
    note(fig, "지도: 2D 시뮬 건물(시드 7) · ● 제보자, 화살표 = 제보자 정면 (예시마다 단서가 복도 쪽을 향하도록 둠) · 회색 = 벽\n색 = 칸당 확률 (진할수록 높음, 색 막대는 지도마다 다름) · 믿음이 낮을수록 확률이 건물 전체로 퍼짐 · "
              "이후 카메라로 본 칸은 (1 − 0.8)배로 깎고, 시간이 지나면 이웃 칸으로 번짐")
    save(fig, "r2_clue_to_map.png")


if __name__ == "__main__":
    accuracy()
    progress()
    flow()
