"""Shared look for the 11-29 report figures (same fonts / node colors as tools/make_overview_figs.py)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/images/report_1129"
OUT.mkdir(parents=True, exist_ok=True)

for _f in ("Regular", "Bold"):
    _p = Path(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{_f}.ttc")
    if _p.exists():
        fm.fontManager.addfont(str(_p))
plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9aa3ad", "axes.labelcolor": "#1f2328", "xtick.color": "#5b636e", "ytick.color": "#5b636e",
    "axes.grid": True, "grid.color": "#e6e9ed", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 14, "axes.titlelocation": "left", "axes.titlepad": 12,
    "font.size": 11.5, "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white",
})

INK, MUTED, GRID = "#1f2328", "#5b636e", "#e6e9ed"
NODE = {"parse": "#7b4fc9", "percep": "#2f7f8f", "search": "#d9730d", "nav": "#2563c9", "low": "#2e8b47"}
BASE = "#8a929c"            # baseline / "before" / no clues (neutral on purpose, always direct-labelled)
CLUE = NODE["search"]       # clue-guided search
WRONG = "#2563c9"           # clues with 1/3 wrong (validated against BASE / CLUE: CVD dE >= 15)
STATUS = {"ok": "#2e8b47", "run": "#c98a0d", "todo": "#8a929c"}
DPI = 150


def title(fig, text, sub=None, color=INK):
    fig.text(0.012, 0.975, text, fontsize=19, weight="bold", color=color, va="top")
    if sub:
        fig.text(0.012, 0.925, sub, fontsize=11.5, color=MUTED, va="top")


def note(fig, text, y=0.012):
    fig.text(0.012, y, text, fontsize=9.5, color=MUTED, va="bottom")


def save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    print("wrote", p.relative_to(ROOT))
    return p


def bar_labels(ax, bars, fmt="{:.0f}", dy=1.0, fs=10, color=INK, inside=False):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + (-dy * 3 if inside else dy), fmt.format(h), ha="center",
                va="top" if inside else "bottom", fontsize=fs, color="white" if inside else color)
