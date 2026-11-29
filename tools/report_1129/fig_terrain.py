"""Report item 5: real-robot map of the 11-29 corridor exploration run - PGO 3D point map vs the cleaned 2.5D terrain
(BLOCK / CREEP / FREE / UNKNOWN) that the planner and the search goal selector use.

    python3 tools/report_1129/fig_terrain.py [--run explore_1129_2040]
Inputs: deploy/logs/nx_1129/maps/<run>.pcd (PGO map), <run>_terrain.npz (deploy/terrain.py), <run>_search.npz (trail,
goals). Matplotlib 3D is not available on this desktop, so the oblique view is a plain rotation + projection.
"""
import argparse

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from style import INK, MUTED, NODE, ROOT, note, plt, save, title

MAPS = ROOT / "deploy/logs/nx_1129/maps"


def read_pcd(p):
    raw = p.read_bytes()
    head, _, body = raw.partition(b"DATA binary\n")
    h = dict(l.split(" ", 1) for l in head.decode().splitlines() if l and not l.startswith("#"))
    fields = h["FIELDS"].split()
    n = int(h["POINTS"])
    a = np.frombuffer(body[: n * 4 * len(fields)], np.float32).reshape(n, len(fields))
    return a[:, :3].astype(float)


def main(run):
    P = read_pcd(MAPS / f"{run}.pcd")
    T = np.load(MAPS / f"{run}_terrain.npz")
    Sr = np.load(MAPS / f"{run}_search.npz")
    cls, (x0, y0), res = T["cls"], T["origin_xy"], float(T["res"])
    H, W = cls.shape
    trail, goals = Sr["trail"], Sr["goals"]
    # local floor per 1 m block (FAST-LIO z drifts along a run, one global floor height is wrong)
    bx, by = np.floor(P[:, 0]).astype(int), np.floor(P[:, 1]).astype(int)
    key = (bx - bx.min()) * 10000 + (by - by.min())
    order = np.argsort(key)
    ks, starts = np.unique(key[order], return_index=True)
    floor = np.empty(len(P))
    for k0, a0, a1 in zip(ks, starts, list(starts[1:]) + [len(P)]):
        ii = order[a0:a1]
        floor[ii] = np.percentile(P[ii, 2], 5)
    hz = P[:, 2] - floor                                         # height above the local floor
    keep = hz < 2.0                                              # drop the ceiling for the views
    Q, hq = P[keep], hz[keep]
    z0 = 0.0
    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(16, 9))
    title(fig, "실로봇 지도: PGO 3D 점군 → 정리된 2.5D 통과 지도",
          f"2026-11-29 복도 자율탐사 실행 ({run}) · Hesai XT16 + FAST-LIO2 + 루프 클로저(PGO) · 점 {len(P):,}개 → 0.1 m 격자 {W}×{H}")
    # (1) oblique view
    ax = fig.add_axes([0.0, 0.12, 0.37, 0.72])
    inb = (Q[:, 0] > x0) & (Q[:, 0] < x0 + W * res) & (Q[:, 1] > y0) & (Q[:, 1] < y0 + H * res)
    cand = np.nonzero(inb)[0]
    idx = rng.choice(cand, min(len(cand), 150000), replace=False)
    q, hh = Q[idx], hq[idx]
    yaw, pitch = np.radians(20), np.radians(50)
    c, s = np.cos(yaw), np.sin(yaw)
    xr, yr = c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]
    u, v = xr, yr * np.cos(pitch) + hh * np.sin(pitch)
    depth = yr * np.sin(pitch) - hh * np.cos(pitch)
    o = np.argsort(-depth)
    sc = ax.scatter(u[o], v[o], c=hh[o], s=0.3, cmap="viridis", vmin=0, vmax=2.0, linewidths=0)
    tu = c * trail[:, 0] - s * trail[:, 1]
    tv = (s * trail[:, 0] + c * trail[:, 1]) * np.cos(pitch) + 0.3 * np.sin(pitch)
    ax.plot(tu, tv, color="#d62728", lw=1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("① PGO 3D 지도 (비스듬히, 천장 제외)", fontsize=13)
    cax = fig.add_axes([0.03, 0.2, 0.15, 0.015])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("바닥 위 높이 (m)", fontsize=9)
    cb.outline.set_visible(False)

    ext = (x0, x0 + W * res, y0, y0 + H * res)
    # (2) top view, points 0.1-1.2 m above the floor
    ax2 = fig.add_axes([0.40, 0.1, 0.29, 0.72])
    band = Q[(hq > 0.1) & (hq < 1.2)]
    ax2.scatter(band[:, 0], band[:, 1], s=0.2, c="#3b3f45", linewidths=0, alpha=0.5)
    ax2.plot(trail[:, 0], trail[:, 1], color="#d62728", lw=1.4, label="로봇 경로")
    ax2.set_xlim(ext[0], ext[1])
    ax2.set_ylim(ext[2], ext[3])
    ax2.set_aspect("equal")
    ax2.set_title("② 위에서 본 점군 (그 자리 바닥 위 0.1–1.2 m)", fontsize=13)
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")

    # (3) 2.5D classes
    ax3 = fig.add_axes([0.70, 0.1, 0.29, 0.72])
    cm = ListedColormap(["#1f2328", NODE["nav"], "#ffffff", "#d5d9de"])
    ax3.imshow(cls, origin="lower", extent=ext, cmap=cm, vmin=-0.5, vmax=3.5, interpolation="nearest")
    ax3.plot(trail[:, 0], trail[:, 1], color="#d62728", lw=1.4)
    g = goals[:: max(1, len(goals) // 60)]
    ax3.scatter(g[:, 0], g[:, 1], marker="*", s=40, c=NODE["search"], edgecolors="k", linewidths=0.4, zorder=5)
    ax3.set_xlim(ext[0], ext[1])
    ax3.set_ylim(ext[2], ext[3])
    ax3.set_aspect("equal")
    ax3.set_yticks([])
    ax3.set_xlabel("x (m)")
    ax3.set_title("③ 2.5D 통과 지도 (0.1 m, 경로 계획·목표 선택용)", fontsize=13)
    n = {k: int((cls == k).sum()) for k in range(4)}
    ax3.legend(handles=[Patch(fc="#1f2328", label=f"막힘 ({n[0]:,}칸)"),
                        Patch(fc=NODE["nav"], label=f"숙이면 통과 ({n[1]:,}칸)"),
                        Patch(fc="#ffffff", ec="#9aa3ad", label=f"통과 ({n[2]:,}칸)"),
                        Patch(fc="#d5d9de", label="모름"),
                        plt.Line2D([], [], color="#d62728", lw=1.6, label="로봇 경로"),
                        plt.Line2D([], [], marker="*", ls="", mfc=NODE["search"], mec="k", ms=9,
                                   label=f"수색 목표 ({len(goals)}개 중 일부)")],
               loc="upper right", fontsize=9.5, frameon=True, facecolor="white", edgecolor="#c9ced6")
    note(fig, "정리 규칙 (deploy/terrain.py): 서로 다른 스캔 여러 개가 맞혀야 장애물 · 나중에 광선이 지나가면 지움(지나간 사람) · 작은 바닥 얼룩 제거 · 로봇 몸 잘라냄 · "
              "루프 클로저로 키프레임이 움직이면 격자를 다시 만듦 → PGO 지도와 항상 일치")
    save(fig, "r5_real_map_pgo_vs_terrain.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="explore_1129_2040")
    main(ap.parse_args().run)
