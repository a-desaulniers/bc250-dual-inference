#!/usr/bin/env python3
"""Draws the charts (GitHub-dark, sketched). Needs matplotlib and PatrickHand-Regular.ttf.

usage: docs/charts.py path/to/PatrickHand-Regular.ttf     (font: https://fonts.google.com/specimen/Patrick+Hand)
"""
import os
import sys

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BG, FG, GREY = "#0d1117", "#c9d1d9", "#6e7681"
BLUE, GREEN, ORANGE, YELLOW = "#58a6ff", "#3fb950", "#f0883e", "#d29922"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")

font_manager.fontManager.addfont(sys.argv[1])
plt.rcParams.update({
    "font.family": font_manager.FontProperties(fname=sys.argv[1]).get_name(), "font.size": 14,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": FG, "axes.labelcolor": FG,
    "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": FG, "axes.spines.top": False, "axes.spines.right": False,
    "path.sketch": (1.2, 100, 2), "axes.linewidth": 1.6, "svg.hashsalt": "bc250", "hatch.color": FG,
})


def save(fig, name):
    fig.patch.set_sketch_params(None)  # straight outer edges
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.2, metadata={"Date": None})
    plt.close(fig)
    with open(path) as f:
        text = "\n".join(line.rstrip() for line in f) + "\n"
    with open(path, "w") as f:
        f.write(text)


def bars(ax, groups, stock, patched, fast, fmt, label=True):
    """Three bars for each group: stock, patched, and patched at 1850 MHz."""
    top = max(stock + patched + fast)
    for i, row in enumerate(zip(stock, patched, fast)):
        for dx, v, c in zip((-0.28, 0, 0.28), row, (GREY, BLUE, GREEN)):
            ax.bar(i + dx, v, 0.25, color=c, edgecolor=FG, linewidth=1.5)
            ax.text(i + dx, v + top * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=14)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, top * 1.15)
    if label:
        ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec=FG) for c in (GREY, BLUE, GREEN)],
                  ["stock llama.cpp", "patched, 1500 MHz", "patched, 1850 MHz"],
                  frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.16), ncols=3, fontsize=13)


def speed():
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    bars(ax, ["12 short prompts\ntemperature 0", "12 short prompts\ntemperature 1", "longer chats\nwith thinking"],
          [52.8, 51.9, 48.8], [90.0, 87.2, 84.7], [98.7, 95.0, 92.8], "{:.0f}")
    ax.set_ylabel("tokens / second")
    fig.suptitle("Generation speed", fontsize=20, y=1.04)
    save(fig, "speed-patched.svg")


def history():
    steps = [("Baseline", 32), ("Tuned\nflags", 38.1), ("MTP spec.\ndecoding", 42), ("1500 MHz\nclock lock", 46.4),
             ("CachyOS +\nBC-250 kernel", 47.8), ("Patched\nllama.cpp", 78.9), ("1850 MHz", 85.9)]
    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    for i, (_, v) in enumerate(steps):
        ax.bar(i, v, 0.62, color=GREEN if i == len(steps) - 1 else GREY, edgecolor=FG, linewidth=1.5)
        ax.text(i, v + 1.5, f"{v:g}", ha="center", va="bottom", fontsize=15)
    ax.set_xticks(range(len(steps)), [n for n, _ in steps])
    ax.set_ylim(0, 98)
    ax.set_ylabel("tokens / second")
    fig.suptitle("Speed history", fontsize=20, y=0.98)
    save(fig, "speed-history.svg")


def power():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.2), width_ratios=(2, 1.15))
    bars(a, ["idle", "writing replies"], [52.4, 69.0], [53.0, 83.3], [62.0, 96.2], "{:.0f}")
    a.set_ylabel("chip power (W)")
    bars(b, ["longer chats"], [1.41], [0.98], [1.04], "{:.2f}", label=False)
    b.set_xlim(-0.6, 0.6)
    b.set_ylabel("joules / token")
    fig.suptitle("Main board: power and energy per token", fontsize=20, y=1.09)
    fig.subplots_adjust(wspace=0.28)
    save(fig, "power.svg")


def memory():
    fig, ax = plt.subplots(figsize=(9, 4))
    for y, gpu, free in ((1, 14.0, 0.2), (0, 10.9, 1.0)):
        other = 16 - gpu - free
        for left, w, c in ((0, gpu, BLUE), (gpu, other, YELLOW), (gpu + other, free, GREEN)):
            ax.barh(y, w, 0.5, left=left, color=c, edgecolor=FG, linewidth=1.5)
        ax.text(gpu / 2, y, f"model + cache  {gpu:g} GiB", ha="center", va="center", color=BG, fontsize=16)
        ax.text(16.2, y, f"{free:g} GiB free", va="center")
    ax.set_yticks([1, 0], ["Second board\n(55% of layers)", "Main board\n(45% + embeddings)"])
    ax.set_xticks(range(0, 17, 4))
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("GiB of the board's 16 GB (shared by CPU and GPU)")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec=FG) for c in (BLUE, YELLOW, GREEN)],
              ["model weights + cache (GPU)", "OS, server, everything else", "free"],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=3, fontsize=13)
    fig.suptitle("Where each board's memory goes (patched build)", fontsize=20, y=1.0)
    save(fig, "memory.svg")


def timeline():
    """A real excerpt of the scheduler trace, in ms. The main board's times are measured. Of the second board's times only the
    ends it was waited for are; the end of an early start is its start plus a normal step (12.9 ms)."""
    second = [(0.3, 13.1, 0), (13.1, 26.0, 1), (27.8, 40.7, 2), (40.9, 53.7, 0), (53.7, 66.6, 1), (68.5, 81.4, 1),
              (83.2, 96.1, 1)]
    layers = [(13.1, 21.8), (27.8, 36.5), (53.7, 62.4), (68.5, 77.2), (83.2, 91.9)]
    drafts = [(0.5, 4.7), (22.8, 27.4), (37.0, 39.8), (41.1, 45.3), (63.5, 68.1), (78.2, 82.8)]
    ends = [21.8, 36.5, 62.4, 77.2, 91.9]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for a, b, kind in second:
        ax.barh(1, b - a, 0.5, left=a, color=(ORANGE, GREEN, BG)[kind], edgecolor=FG, linewidth=1.5,
                hatch="//" if kind == 2 else None)
    for a, b in layers:
        ax.barh(0, b - a, 0.5, left=a, color=BLUE, edgecolor=FG, linewidth=1.5)
    for a, b in drafts:
        ax.barh(0, b - a, 0.5, left=a, color=YELLOW, edgecolor=FG, linewidth=1.5)
    for i, e in enumerate(ends):
        ax.plot([e, e], [-0.42, 1.42], color=FG, linewidth=1.2, linestyle=(0, (4, 4)))
        ax.text(e, 1.46, f"step {i + 1}\ndone", ha="center", va="bottom", fontsize=12)
    ax.set_yticks([1, 0], ["Second\nboard", "Main\nboard"])
    ax.set_xlim(-0.5, 97)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("milliseconds")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec=FG, hatch=h) for c, h in
               ((ORANGE, None), (GREEN, None), (BG, "//"), (BLUE, None), (YELLOW, None))],
              ["layers", "early start, right", "early start, wrong", "layers + output", "drafting"],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=5, fontsize=13)
    fig.suptitle("Both boards at work: five steps, about two tokens each", fontsize=20, y=1.1)
    save(fig, "timeline-patched.svg")


for chart in (speed, history, power, memory, timeline):
    chart()
