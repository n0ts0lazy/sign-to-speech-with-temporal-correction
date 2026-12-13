"""Render the archived V1 and December V1-optimized logs without touching the trainer."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "V1.0/results"
RUN = RESULTS / "windows/mvit_full_20261212_231420"


def load(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [(int(r["epoch"]), float(r["train_acc"]), float(r["val_acc"]))
                for r in csv.DictReader(stream) if r.get("val_acc")]
    assert [r[0] for r in rows] == list(range(1, len(rows)+1))
    return rows


def render():
    old, new = load(RESULTS / "training_log_mvit_WLASL.csv"), load(RUN / "training_log_mvit.csv")
    navy, blue, orange = "#172c43", "#007a78", "#b64a13"
    plt.rcParams.update({"font.size": 10, "text.color": navy, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#bdcbd4", "axes.labelcolor": navy})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    fig.subplots_adjust(left=.075, right=.965, bottom=.15, top=.80, hspace=.43, wspace=.18)
    fig.text(.04, .932, "MViT   /   Learning progression", fontsize=21, weight="bold")
    fig.text(.04, .884, f"V1-optimized through epoch {len(new)}     •     V1 through epoch {len(old)}     •     Top-1 accuracy by epoch", fontsize=12)
    fig.legend([Line2D([], [], color=c, lw=3) for c in (blue, orange)],
               ["V1-optimized", "V1"], ncol=2, loc="upper right", bbox_to_anchor=(.975,.963),
               frameon=False, fontsize=12)
    for col, limit in enumerate([min(len(old), len(new)), max(len(old), len(new))]):
        for idx, metric in enumerate(["Training", "Evaluation"]):
            ax = axes[idx, col]
            title = f"First {limit} epochs" if not col else "Full recorded history"
            ax.set_title(f"{metric}   /   {title}", loc="left", color=navy, weight="bold", pad=12)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e1e9ec")
            ax.set_xlim(.65, limit+.4)
            ax.set_ylim(-2 if idx else -4, 100 if not idx else max(45, max(r[2] for r in new)+7))
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.tick_params(colors="#476077", length=0, pad=6)
            if limit == 68:
                ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 68])
            elif limit == 119:
                ax.set_xticks([1, 20, 40, 60, 80, 100, 119])
            if idx:
                ax.set_xlabel("Epoch")
            for rows, color in [(old, orange), (new, blue)]:
                sparse = idx and rows is old
                points = [(r[0], r[idx+1]) for r in rows if r[0] <= limit and
                          (not sparse or r[0] == 1 or r[0] % 10 == 0)]
                x, y = zip(*points)
                ax.plot(x, y, color=color, lw=2.4, ls="--" if sparse else "-",
                        marker="o" if sparse or not col else None, ms=4 if sparse else 3)
                if not col and rows is old:
                    continue
                ep, score = max(points, key=lambda p: p[1])
                right = ep > .72*limit
                ax.scatter(ep, score, s=44, color=color, edgecolors="white", zorder=4)
                ax.annotate(f"{score:.2f}%  ·  E{ep}", (ep,score), xytext=(-4 if right else 6, 10),
                            textcoords="offset points", ha="right" if right else "left",
                            color=color, weight="bold", fontsize=9)
    fig.text(.04,.055,"V1 pooled validation and test. Orange dots show measured evaluations and dashed lines connect them. Skipped epochs are omitted.")
    fig.text(.04,.027,"V1-optimized evaluates validation alone every epoch. Split membership and training set sizes differ between runs.")
    fig.savefig(ROOT / "mvit-progression.png", dpi=150)
    plt.close(fig)
    print(len(old),len(new),new[-1])


if __name__ == "__main__":
    render()
