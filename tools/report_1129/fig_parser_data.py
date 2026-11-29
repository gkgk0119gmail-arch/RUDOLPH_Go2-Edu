"""Report item 2 (added 11-29): what the clue parser was trained on, and how its output changes when a sentence is
edited step by step (real fine-tuned model output).

    python3 tools/report_1129/fig_parser_data.py
Training data: sim/results/clue/train_v1.jsonl (8,000 template sentences, clue/gen_train.py; train_lora.py shuffles and
holds out 200 for a loss check). Tests: pilot_llm_v1.jsonl (150, LLM-written), c_sentences.jsonl (720, sim buildings).
Variants: tools/report_1129/data/variants.jsonl (written for this figure), parsed on the lab RTX 5090 with
clue/ft_eval.py: Qwen3-VL-8B + LoRA lora_8b_v1 (prompt ft1) -> variants_ft1.jsonl, base + prompt v3f -> variants_v3f.jsonl.
"""
import json
import re
import sys
from collections import Counter

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from style import BASE, CLUE, INK, MUTED, NODE, ROOT, STATUS, note, plt, save, title

sys.path.insert(0, str(ROOT / "sim"))
from clue import belief as B  # noqa: E402
from clue import search2d as S2  # noqa: E402

R = ROOT / "sim/results/clue"
DD = ROOT / "tools/report_1129/data"
P = NODE["parse"]
MONO = ["DejaVu Sans Mono", "Noto Sans CJK JP"]


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def jtxt(d, width=44):
    s = json.dumps(d, ensure_ascii=False, separators=(", ", ": "))
    out, cur = [], ""
    for part in re.split(r"(?<=,) ", s):
        if len(cur) + len(part) > width and cur:
            out.append(cur)
            cur = "  " + part
        else:
            cur += ("" if not cur else " ") + part
    out.append(cur)
    return out


# ------------------------------------------------------------------------------------------------ training data
def train_data():
    T = rows(R / "train_v1.jsonl")
    pilot = rows(R / "pilot_llm_v1.jsonl")
    csent = rows(R / "c_sentences.jsonl")
    g = [r["gold"] for r in T]
    n = len(T)
    cats = [
        ("방향 (8방향)", lambda x: x["direction_deg"] is not None),
        ("거리 (숫자 m)", lambda x: x["distance_m"] is not None),
        ("거리 (가깝/멀다)", lambda x: x["distance_qual"] is not None),
        ("방 번호·옆방·마지막 방", lambda x: any(t.startswith("room:") for t in x["semantic"])),
        ("복도 (안쪽·왼/오른쪽)", lambda x: any(t.startswith("corridor:") for t in x["semantic"])),
        ("복도 편 (side)", lambda x: any(t.startswith("side:") for t in x["semantic"])),
        ("꺾기 (turn)", lambda x: any(t.startswith("turn:") for t in x["semantic"])),
        ("장소·물건 (place / near / under)", lambda x: any(t.split(":")[0] in ("place", "near", "under") for t in x["semantic"])),
        ("인원 숫자", lambda x: x["count"] is not None),
        ("'여러 명'", lambda x: x["count_qual"] is not None),
        ("인상착의", lambda x: bool(x["appearance"])),
        ("갇힘 / 이동 중", lambda x: x["mobility"] is not None),
        ("층", lambda x: x["floor"] is not None or x["floor_rel"] is not None),
        ("확신도 mid (\"~것 같아요\")", lambda x: x["certainty"] == "mid"),
        ("확신도 low (\"잘 모르겠지만\")", lambda x: x["certainty"] == "low"),
    ]
    surf = [
        ("말 끊김·더듬기 (…)", lambda s: "…" in s),
        ("다급한 말 (제발요·빨리요·살려주세요)", lambda s: bool(re.search("제발|빨리|살려|도와", s))),
        ("한글 숫자 (이십 미터)", lambda s: bool(re.search("[일이삼사오육칠팔구십백]+ ?미터", s))),
        ("반말 (로봇아·너)", lambda s: bool(re.search("로봇아|너 |네 |너한테", s))),
    ]
    utt = Counter(x["utterance"] for x in g)

    fig = plt.figure(figsize=(16, 9))
    title(fig, "제보 해석기 학습 데이터: 정답 JSON을 먼저 뽑고 문장을 만든 합성 데이터 8,000개",
          "clue/gen_train.py · 정답(필드 조합)을 무작위로 정한 뒤 여러 말투 틀 중 하나로 문장화 · 시험 문장과 같거나 거의 같은 문장은 제외 · 실제 사람 녹음 아님")
    # (1) field coverage
    ax = fig.add_axes([0.2, 0.37, 0.25, 0.47])
    labs = [c for c, _ in cats][::-1]
    vals = [100 * sum(f(x) for x in g) / n for _, f in cats][::-1]
    bs = ax.barh(range(len(labs)), vals, 0.66, color=P)
    for b_, v in zip(bs, vals):
        ax.text(v + 0.8, b_.get_y() + b_.get_height() / 2, f"{v:.0f} %", va="center", fontsize=9.5)
    ax.set_yticks(range(len(labs)), labs, fontsize=10)
    ax.set_xlim(0, 75)
    ax.set_title("정답에 들어 있는 정보 (문장 비율)", fontsize=12.5)
    ax.grid(axis="y", visible=False)
    # surface forms + utterance
    ax2 = fig.add_axes([0.2, 0.1, 0.25, 0.17])
    sl = [s for s, _ in surf][::-1] + ["구조 요청 (help)", "무관한 말 (other)"][::-1]
    sv = [100 * sum(f(r["clue"]) for r in T) / n for _, f in surf][::-1]
    sv = [100 * utt["other"] / n, 100 * utt["help"] / n] + sv
    sl = ["무관한 말 (other)", "구조 요청 (help)"] + [s for s, _ in surf][::-1]
    cols = [BASE, BASE] + ["#a98bdc"] * len(surf)
    bs = ax2.barh(range(len(sl)), sv, 0.66, color=cols)
    for b_, v in zip(bs, sv):
        ax2.text(v + 0.8, b_.get_y() + b_.get_height() / 2, f"{v:.0f} %", va="center", fontsize=9.5)
    ax2.set_yticks(range(len(sl)), sl, fontsize=10)
    ax2.set_xlim(0, 75)
    ax2.set_title("말투 · 단서가 아닌 말", fontsize=12.5)
    ax2.grid(axis="y", visible=False)

    # (2) split + length
    ax3 = fig.add_axes([0.52, 0.64, 0.2, 0.2])
    parts = [("학습", 7800, P), ("검증\n(loss 확인)", 200, "#a98bdc"), ("시험 A\nLLM이 쓴 구어", len(pilot), CLUE),
             ("시험 B\n시뮬 건물 문장", len(csent), NODE["nav"])]
    bs = ax3.barh(range(len(parts))[::-1], [p_[1] for p_ in parts], 0.62, color=[p_[2] for p_ in parts])
    for b_, (lab, v, _) in zip(bs, parts):
        ax3.text(v + 80, b_.get_y() + b_.get_height() / 2, f"{v:,}", va="center", fontsize=10)
    ax3.set_yticks(range(len(parts))[::-1], [p_[0] for p_ in parts], fontsize=9.5)
    ax3.set_xlim(0, 9800)
    ax3.set_title("데이터 나누기 (문장 수)", fontsize=12.5)
    ax3.grid(axis="y", visible=False)
    ax3.text(0, -1.75, "학습·검증 = 합성 틀 문장, 시험 = 다른 방법으로 만든 문장", fontsize=9, color=MUTED)
    ax4 = fig.add_axes([0.52, 0.12, 0.2, 0.4])
    bins = np.arange(0, 110, 5)
    for lab, rs, col in (("학습 8,000", T, P), ("시험 A 150", pilot, CLUE), ("시험 B 720", csent, NODE["nav"])):
        L = [len(r["clue"]) for r in rs]
        h, _ = np.histogram(L, bins)
        ax4.step(bins[:-1], 100 * h / len(L), where="post", color=col, lw=2, label=f"{lab} (중앙 {np.median(L):.0f}자)")
    ax4.set_xlabel("문장 길이 (글자)")
    ax4.set_ylabel("비율 (%)")
    ax4.set_title("문장 길이 분포", fontsize=12.5)
    ax4.legend(fontsize=9, loc="upper right")

    # (3) examples
    ex_ids = []
    want = [lambda x: x["semantic"] and any(t.startswith("side:") for t in x["semantic"]) and x["mobility"] == "static",
            lambda x: x["certainty"] == "low" and x["direction_deg"] is not None,
            lambda x: x["anchor"] == "robot" and x["distance_m"] is not None,
            lambda x: any(t.startswith("corridor:inner") for t in x["semantic"]),
            lambda x: x["utterance"] == "help",
            lambda x: x["count_qual"] == "several" and x["appearance"]]
    for f in want:
        for r in T[200:]:
            if f(r["gold"]) and r["id"] not in ex_ids and len(r["clue"]) < 62:
                ex_ids.append(r["id"])
                break
    byid = {r["id"]: r for r in T}
    fig.text(0.745, 0.86, "합성 문장 → 학습 정답 (말한 필드만 쓰는 JSON)", fontsize=12.5, weight="bold", color=INK, va="top")
    y = 0.815
    for i in ex_ids:
        r = byid[i]
        s = r["clue"]
        lines = [s[:31], s[31:]] if len(s) > 31 else [s]
        for k, ln in enumerate(lines):
            fig.text(0.745, y - k * 0.024, ("“" if k == 0 else " ") + ln + ("”" if k == len(lines) - 1 else ""),
                     fontsize=10, color=INK, va="top")
        y -= 0.024 * len(lines) + 0.004
        for ln in jtxt(r["target"], 50):
            fig.text(0.75, y, ln, fontsize=8.4, family=MONO, color=P, va="top")
            y -= 0.021
        y -= 0.014
    note(fig, "학습: Qwen3-VL-8B 언어 부분 LoRA rank 16, 2 에폭 975 스텝, 배치 16 (RTX 5090, 14분) · 비율은 한 문장에 여러 정보가 겹치므로 합이 100 %를 넘음")
    save(fig, "r2_train_data.png")


# ------------------------------------------------------------------------------------------------ variants
FIELDS_SHOW = ("utterance", "anchor", "direction_deg", "distance_m", "semantic", "count", "mobility", "certainty",
               "appearance")


def short(d):
    """non-default fields only (what the fine-tuned model writes)."""
    out = {}
    for k in FIELDS_SHOW:
        v = d.get(k)
        if k == "utterance" and v == "clue":
            continue
        if k == "certainty" and v == "high":
            continue
        if v in (None, [], {}):
            continue
        out[k] = v
    return out


def ladder():
    ft = {r["id"]: r for r in rows(DD / "variants_ft1.jsonl")}
    ids = ["V1", "V2", "V3", "V4", "V5", "V6"]
    change = {"V1": "시작", "V2": "오른쪽 → 왼쪽", "V3": "20 m → 10 m쯤", "V4": "+ \"잘 모르겠지만\"",
              "V5": "방향·거리 대신 방 번호", "V6": "+ 두 명, 갇혀"}
    b = S2.make_building(7)
    g = b.grid
    H, W = g.shape
    yc = int(np.median(np.nonzero(g[:, W // 2] == S2.FREE)[0]))
    origin, facing = (yc, W // 2), np.pi / 2              # reporter mid-corridor, facing the north wall
    fig = plt.figure(figsize=(16, 10.5))
    title(fig, "문장을 조금씩 바꾸면 해석 결과와 확률 지도가 어떻게 바뀌나",
          "미세조정 모델(Qwen3-VL-8B + LoRA) 실제 출력 · 이 그림을 위해 새로 쓴 문장 6개를 연구실 RTX 5090에서 해석 · 굵은 보라 = 앞 줄에서 바뀐 필드 · ✓ 정답 일치 ✗ 틀림")
    prev = {}
    rh = 0.137
    for i, cid in enumerate(ids):
        r = ft[cid]
        pred = short(r["pred"])
        y0 = 0.845 - i * rh
        okall = r["ok"]["all"]
        fig.text(0.012, y0 - 0.012, change[cid], fontsize=10, color=MUTED, va="top")
        fig.text(0.012, y0 - 0.045, "“" + r["clue"] + "”", fontsize=12, color=INK, va="top")
        # json with changed fields highlighted
        x = 0.385
        fig.text(x, y0 - 0.012, "✓" if okall else "✗", fontsize=16, color=STATUS["ok"] if okall else "#c0392b",
                 va="top", weight="bold")
        yy = y0 - 0.014
        for k, v in pred.items():
            changed = prev.get(k) != v
            fig.text(x + 0.018, yy, f"{k}: {json.dumps(v, ensure_ascii=False)}", fontsize=10, family=MONO,
                     color=P if changed else MUTED, weight="bold" if changed else "normal", va="top")
            yy -= 0.021
        gone = [k for k in prev if k not in pred]
        if gone:
            fig.text(x + 0.018, yy, "없어짐: " + ", ".join(gone), fontsize=9.5, family=MONO, color=P, va="top")
            yy -= 0.021
        if r["problems"]:
            fig.text(x + 0.018, yy, "원문: " + r["raw"][r["raw"].find("\"semantic"):][:36] + "… (형식 오류 → 버려짐)", fontsize=9, family=MONO,
                     color=MUTED, va="top")
            yy -= 0.021
        if not okall:
            gold = short(r["gold"])
            diff = {k: gold.get(k) for k in set(gold) | set(pred) if gold.get(k) != pred.get(k)}
            fig.text(x + 0.018, yy - 0.001, "정답: " + ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}"
                                                           for k, v in diff.items()),
                     fontsize=9.5, color="#c0392b", va="top")
        prev = pred
        # map
        ax = fig.add_axes([0.665, y0 - rh + 0.012, 0.3, rh - 0.016])
        ax.imshow(np.where(g == S2.OCC, 1.0, np.nan), cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
        clue = dict(r["pred"])
        if clue.get("direction_deg") is not None or clue.get("distance_m") is not None:
            pk = np.where(g == S2.OCC, np.nan, 100 * B.clue_prior(g, S2.CELL, origin, facing, clue))
            ax.imshow(pk, cmap="YlOrRd", interpolation="nearest", vmin=0, vmax=np.nanmax(pk))
            ax.plot(origin[1], origin[0], "o", ms=7, mfc="cyan", mec="k")
            L = 3.0 / S2.CELL
            ax.annotate("", xy=(origin[1], origin[0] - L), xytext=(origin[1], origin[0]),
                        arrowprops=dict(arrowstyle="-|>", color="#0b7285", lw=1.6))
        else:     # semantic clue: the room it names (gold) vs what the model wrote
            room = next((rm for rm in b.rooms if rm["side"] == "left" and rm["ordinal"] == 2), None)
            if room:
                ry0, ry1, rx0, rx1 = room["box"]
                ax.add_patch(Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, fc="#2e8b47", alpha=0.25, ec="#2e8b47",
                                       lw=2, ls="--"))
                ax.text((rx0 + rx1) / 2, (ry0 + ry1) / 2, "정답: 복도 왼편\n두 번째 방", ha="center", va="center",
                        fontsize=8.5, color="#1e6b35", weight="bold")
            sy, sx = b.start
            ax.plot(sx, sy, "s", ms=7, mfc="white", mec="k")
            ax.text(W * 0.98, H * 0.5, "모델: corridor:left\n(왼쪽 복도로 읽음 →\n방을 특정 못 함)", ha="right", va="center",
                    fontsize=8.5, color="#c0392b",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#c0392b", lw=0.8))
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_color("#c9ced6")
    fig.text(0.665, 0.875, "모델 출력으로 만든 확률 지도 (● 제보자, 화살표 = 정면, 진할수록 확률 높음)", fontsize=10, color=MUTED)
    note(fig, "방 번호 단서(V5·V6)는 확률을 그 방에 모으는데, 모델이 '왼편(side)'을 '왼쪽 복도(corridor)'로 읽는 알려진 오류가 이 문장에서도 나옴 (V6은 토큰 형식까지 깨짐 → 지도에서 버려짐). "
              "방 지도는 시뮬 건물에서 방 라벨이 생긴 뒤 기준", y=0.012)
    save(fig, "r2_parse_variants.png")


def extras():
    ft = {r["id"]: r for r in rows(DD / "variants_ft1.jsonl")}
    v3 = {r["id"]: r for r in rows(DD / "variants_v3f.jsonl")}
    pil = {r["id"]: r for r in rows(R / "parse_ft1_pilot.jsonl")}
    items = [("E1", "로봇 기준·머뭇거림", ft), ("E6", "물건 옆", ft), ("E3", "본인 구조 요청", ft),
             ("E2", "구조 요청 + 남의 위치", ft), ("E4", "무관한 말", ft), ("E5", "짧은 답 (기준 모호)", ft),
             ("L004", "시험 A: 없는 정보 지어냄", pil), ("L077", "시험 A: 장소 기준 방향", pil)]
    fig = plt.figure(figsize=(16, 9))
    title(fig, "해석 예시: 맞은 것과 틀린 것",
          "E = 이 그림을 위해 새로 쓴 문장 (5090에서 해석) · L = 기존 시험 세트 A의 실제 오답 · 미세조정 모델 출력은 말한 필드만 씀 · 오른쪽 = 같은 문장, 미세조정 전 프롬프트 v3f")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    for x, t in ((3, "문장"), (60, "미세조정 모델 (LoRA)"), (112, "정답과 다른 점"), (140, "미세조정 전 (v3f)")):
        ax.text(x, 79, t, fontsize=11.5, weight="bold", color=MUTED, va="center")
    y = 75.5
    for cid, tag, src in items:
        r = src[cid]
        ok = r["ok"]["all"]
        pred, gold = short(r["pred"] or {}), short(r["gold"])
        ax.add_patch(FancyBboxPatch((2, y - 8.2), 156, 7.6, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc="#f3f8f4" if ok else "#fdf0ee", ec="none"))
        ax.text(3.5, y - 1.6, f"{cid} · {tag}", fontsize=9.5, color=MUTED, va="center")
        s = r["clue"]
        ax.text(3.5, y - 4.6, "“" + (s if len(s) < 40 else s[:40] + "\n " + s[40:]) + "”", fontsize=11, color=INK,
                va="center", linespacing=1.3)
        ax.text(57, y - 3.8, "✓" if ok else "✗", fontsize=16, weight="bold",
                color=STATUS["ok"] if ok else "#c0392b", va="center")
        for k, ln in enumerate(jtxt(pred if pred else {"utterance": "clue"}, 46)[:3]):
            ax.text(60, y - 2.0 - k * 2.3, ln, fontsize=9.4, family=MONO, color=INK, va="center")
        if not ok:
            diff = [f"{k}: " + ("(없음)" if gold.get(k) is None else json.dumps(gold.get(k), ensure_ascii=False)) for k in sorted(set(gold) | set(pred))
                    if gold.get(k) != pred.get(k)]
            for k, ln in enumerate(diff[:3]):
                ax.text(112, y - 2.0 - k * 2.3, "정답 " + ln, fontsize=9.2, color="#c0392b", va="center",
                        family=MONO)
        if cid not in v3:
            ax.text(140, y - 3.8, "—", fontsize=9.6, color=MUTED, va="center")
        if cid in v3:
            ok3 = v3[cid]["ok"]["all"]
            bad3 = [k for k, v in v3[cid]["ok"].items() if not v and k != "all"]
            ax.text(140, y - 3.8, "✓ 일치" if ok3 else "✗ " + ", ".join(bad3[:2]) + (" 외" if len(bad3) > 2 else ""), fontsize=9.6,
                    color=STATUS["ok"] if ok3 else "#c0392b", va="center")
        y -= 8.6
    note(fig, "E5 '저기 왼쪽이요': 스키마상 말한 사람 기준(reporter)이 정답이지만, 11-27부터 로봇은 방향 단서를 모두 로봇 기준으로 받기로 해서 실제 사용에는 영향이 작음 · "
              "E2: '우리 애' = 1명으로 볼지는 판단의 문제", y=0.015)
    save(fig, "r2_parse_examples.png")


if __name__ == "__main__":
    train_data()
    ladder()
    extras()
