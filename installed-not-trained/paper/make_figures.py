"""Static figures for the paper, drawn from the measured results (data/night/*.json, writeup/article_data.json).

    uv run --with matplotlib python paper/make_figures.py

Writes paper/figures/*.pdf (for LaTeX) and *.png (for a quick look).
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from programs import hanoi  # noqa: E402

OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

PROG, LATE, CTRL, INK, MUTED, RULE = "#D55E00", "#0072B2", "#8C8C8C", "#1a1a1a", "#5f5f5f", "#d0d0d0"
PROG_TINT, LATE_TINT, CTRL_TINT = "#fbe3d3", "#d6e8f5", "#efefef"
W = 6.5  # text width in inches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def night(name):
    return json.load(open(os.path.join(ROOT, "data", "night", name + ".json")))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


def blank(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


def box(ax, x, y, w, h, text="", fc="white", ec=MUTED, lw=0.7, size=8, color=INK, weight="normal", r=0.04):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight)


def arrow(ax, p0, p1, color=INK, lw=0.8, rad=0.0, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=7, lw=lw, color=color, connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ Figure 1: where the loop lives
def fig_loop():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.55))
    ax = axes[0]
    blank(ax, (0, 10), (0, 6.4))
    ax.text(0, 6.1, "A purpose-built network", weight="bold", fontsize=9, va="center")
    ax.text(0, 5.55, "one block, applied as many times as needed", color=MUTED, va="center")
    box(ax, 0.2, 1.9, 1.7, 1.3, "input", fc=CTRL_TINT)
    box(ax, 3.3, 1.5, 3.0, 2.1, "one block\n(written by hand)", fc=LATE_TINT, ec=LATE)
    box(ax, 7.9, 1.9, 1.9, 1.3, "answer", fc=CTRL_TINT)
    arrow(ax, (1.9, 2.55), (3.3, 2.55))
    arrow(ax, (6.3, 2.55), (7.9, 2.55))
    ax.plot([5.7, 5.7, 3.9, 3.9], [3.6, 4.35, 4.35, 3.75], color=LATE, lw=1.1, solid_joinstyle="round")
    arrow(ax, (3.9, 3.8), (3.9, 3.6), color=LATE, lw=1.1)
    ax.text(4.8, 4.75, "repeat over depth", color=LATE, ha="center", va="center")
    ax.text(4.8, 0.9, "the state stays inside the network", color=MUTED, ha="center", va="center")

    ax = axes[1]
    blank(ax, (0, 10), (0, 6.4))
    ax.text(0, 6.1, "A pretrained language model", weight="bold", fontsize=9, va="center")
    ax.text(0, 5.55, "32 different layers, each run once per token", color=MUTED, va="center")
    xs = [0.9, 3.3, 5.7, 8.1]
    cw = 1.2
    labels = ["token $t{-}1$", "token $t$", "token $t{+}1$", "token $t{+}2$"]
    for i, (x, lab) in enumerate(zip(xs, labels)):
        for k in range(5):
            fc = PROG_TINT if k == 0 else "white"
            ec = PROG if k == 0 else RULE
            ax.add_patch(Rectangle((x, 2.0 + 0.5 * k), cw, 0.38, fc=fc, ec=ec, lw=0.7))
        ax.text(x + cw / 2, 1.15, lab, ha="center", va="center", fontsize=7.5)
        if i < 3:
            gx, nx = x + cw + 0.6, xs[i + 1] + cw / 2
            ax.plot([x + cw / 2, x + cw / 2, gx, gx, nx, nx], [4.38, 4.85, 4.85, 1.6, 1.6, 1.85], color=PROG, lw=1.0, solid_joinstyle="round")
            arrow(ax, (nx, 1.8), (nx, 2.0), color=PROG, lw=1.0)
    ax.text(0.75, 2.19, "0", ha="right", va="center", fontsize=6.5, color=PROG)
    ax.text(0.75, 4.19, "31", ha="right", va="center", fontsize=6.5, color=MUTED)
    ax.text(0.75, 3.19, "layer", ha="right", va="center", fontsize=6.5, color=MUTED, rotation=90)
    ax.text(5.0, 0.4, "the only loop: each written token is read back in, so the state is the text", color=PROG, ha="center", va="center", fontsize=8)
    save(fig, "loop")


# ------------------------------------------------------------------ Figure 2: Hanoi as a counter on a tape
def fig_tape():
    n = 3
    line0 = hanoi.initial_line(n)
    syms = [s for s in hanoi.run(n) if s is not None]
    lines = [line0] + [syms[i : i + n + 1] for i in range(0, len(syms), n + 1)]
    fig, ax = plt.subplots(figsize=(W, 3.75))
    blank(ax, (-2.6, 12.6), (-1.1, 10.4))
    cw, ch = 1.25, 0.82
    x0 = 1.1
    heads = ["column 1\ndisk 1", "column 2\ndisk 2", "column 3\ndisk 3", "column 4\nend of line"]
    for j, t in enumerate(heads):
        ax.text(x0 + j * (cw + 0.18) + cw / 2, 9.7, t, ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.text(-2.5, 9.25, "move", ha="left", va="center", fontsize=7.5, color=MUTED)
    ax.text(-1.2, 9.25, "counter", ha="left", va="center", fontsize=7.5, color=MUTED)
    ax.text(7.4, 9.25, "what the line means", ha="left", va="center", fontsize=7.5, color=MUTED)
    names = "ABC"
    prev = None
    for i, line in enumerate(lines):
        y = 8.1 - i * 1.0
        ax.text(-2.5, y + ch / 2, str(i), ha="left", va="center", fontsize=8)
        ax.text(-1.2, y + ch / 2, format(i, "03b"), ha="left", va="center", fontsize=8, family="monospace")
        carry_in = 1
        moved = None
        for j, (col, sym, carry) in enumerate(line):
            x = x0 + j * (cw + 0.18)
            if sym == hanoi.STOP:
                box(ax, x, y, cw, ch, "stop", fc=CTRL_TINT if i else "white", ec=RULE, size=7.5, color=MUTED, r=0.08)
                continue
            stopped = i > 0 and carry_in == 1 and carry == 0
            passed = i > 0 and carry == 1
            fc = PROG if stopped else "white"
            ec = PROG if (stopped or passed) else (RULE if i else MUTED)
            box(ax, x, y, cw, ch, f"{sym[0]}  {names[sym[1]]}", fc=fc, ec=ec, lw=1.2 if passed else 0.7, size=8.5, color="white" if stopped else INK, weight="bold" if stopped else "normal", r=0.08)
            if stopped:
                moved = (col, names[prev[j][1][1]], names[sym[1]])
            carry_in = carry
        if len(line) == n:  # the last sweep: the carry runs off the end and the program halts
            box(ax, x0 + n * (cw + 0.18), y, cw, ch, "halt", fc=INK, ec=INK, size=7.5, color="white", weight="bold", r=0.08)
        if i == 0:
            ax.text(7.4, y + ch / 2, "typed by a person: all disks on peg A", ha="left", va="center", fontsize=8, color=MUTED)
        elif moved is None:
            ax.text(7.4, y + ch / 2, "the carry reaches the end: all moves made", ha="left", va="center", fontsize=8)
        else:
            ax.text(7.4, y + ch / 2, f"disk {moved[0]} moves {moved[1]} $\\to$ {moved[2]}", ha="left", va="center", fontsize=8)
        prev = line
    # one read, drawn: the symbol in line 3, column 1 reads column 2 of line 2
    xa = x0 + cw + 0.05
    ya = 8.1 - 3 * 1.0 + ch * 0.55
    xb = x0 + (cw + 0.18) + cw * 0.3
    yb = 8.1 - 2 * 1.0
    arrow(ax, (xa - 0.3, ya + 0.34), (xb, yb - 0.02), color=LATE, rad=-0.35, lw=1.0)
    box(ax, x0, -0.95, 0.5, 0.36, "", fc="white", ec=PROG, lw=1.2, r=0.06)
    ax.text(x0 + 0.65, -0.77, "carry passed through", fontsize=7.5, va="center", color=MUTED)
    box(ax, x0 + 3.6, -0.95, 0.5, 0.36, "", fc=PROG, ec=PROG, r=0.06)
    ax.text(x0 + 4.25, -0.77, "carry stopped: this disk moves", fontsize=7.5, va="center", color=MUTED)
    save(fig, "tape")


# ------------------------------------------------------------------ Figure 3: the head's weights, before and after
def fig_head():
    a = json.load(open(os.path.join(ROOT, "writeup", "article_data.json")))
    cmap = LinearSegmentedColormap.from_list("prog", ["#3f6f96", "#ffffff", PROG])
    parts = [("k", "key rows\n(one per column)"), ("q", "query rows"), ("v", "value rows\n(one per channel)"), ("z", "gate rows")]
    fig = plt.figure(figsize=(W, 4.6))
    gs = fig.add_gridspec(4, 2, height_ratios=[11, 11, 58, 58], hspace=0.16, wspace=0.05, left=0.14, right=0.93, top=0.93, bottom=0.07)
    im = None
    for c, side in enumerate(("before", "after")):
        for r, (key, label) in enumerate(parts):
            ax = fig.add_subplot(gs[r, c])
            M = np.array(a[side][key])[:, :100]
            im = ax.imshow(M, cmap=cmap, vmin=-20, vmax=20, aspect="auto", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(RULE)
            if c == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=7.5, labelpad=6)
            if r == 0:
                ax.set_title("As shipped" if side == "before" else "After installing", fontsize=9, weight="bold", pad=5)
            if r == 3:
                ax.set_xlabel("the program's 100 symbols, grouped by tape column", fontsize=7.5, color=MUTED)
                for j in range(1, 10):
                    ax.axvline(9 * j - 0.5, color=RULE, lw=0.3)
    cax = fig.add_axes([0.945, 0.25, 0.012, 0.5])
    cb = fig.colorbar(im, cax=cax, ticks=[-20, 0, 20])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.ax.set_yticklabels(["$-20$\noff", "0", "$+20$\non"])
    save(fig, "head")


# ------------------------------------------------------------------ Figure 4: cost on unrelated text
def fig_cost():
    cost, ml = night("cost"), night("multilingual")
    rows = [
        ("head deleted (first head)", "One head deleted", CTRL),
        ("hanoi patch", "Patch: Hanoi", PROG),
        ("head deleted (both heads)", "Two heads deleted", CTRL),
        ("hanoi + rule 110 patches", "Patches: Hanoi + Rule 110", PROG),
        ("launchable: hanoi", "Launchable: Hanoi", LATE),
        ("launchable: hanoi + rule 110", "Launchable: Hanoi + Rule 110", LATE),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.05), gridspec_kw={"wspace": 0.12, "left": 0.235, "right": 0.985, "top": 0.82, "bottom": 0.14})
    panels = [
        ("English prose and code", "mean KL, 51,200 tokens", [cost["summary"][k]["all"]["kl"] for k, _, _ in rows], "{:.4f}"),
        ("Wikipedia, twelve tape scripts", "mean KL, 18,432 tokens", [ml["builds"][k]["kl"] for k, _, _ in rows], "{:.4f}"),
        ("Free writing", "identical continuations of 100", [cost["continuations"][k]["identical"] for k, _, _ in rows], "{:d}"),
    ]
    y = np.arange(len(rows))[::-1]
    for ax, (title, sub, vals, fmt) in zip(axes, panels):
        ax.barh(y, vals, height=0.62, color=[c for _, _, c in rows])
        top = max(vals)
        for yy, v in zip(y, vals):
            ax.text(v + top * 0.03, yy, fmt.format(v), va="center", ha="left", fontsize=7.5)
        ax.set_xlim(0, top * 1.32)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(y)
        ax.set_yticklabels([lab for _, lab, _ in rows] if ax is axes[0] else [], fontsize=8)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([])
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.text(0, 1.14, title, transform=ax.transAxes, fontsize=8.5, weight="bold", va="bottom")
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")
    save(fig, "cost")


# ------------------------------------------------------------------ Figure 5: the hidden token
def fig_blind():
    a = json.load(open(os.path.join(ROOT, "writeup", "article_data.json")))["layers"]
    x = np.arange(33)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"wspace": 0.28, "left": 0.07, "right": 0.9, "top": 0.8, "bottom": 0.17})
    ax = axes[0]
    ax.plot(x, a["launch"]["patch"], color=PROG, lw=1.6)
    ax.plot(x, a["launch"]["late"], color=LATE, lw=1.6)
    ax.axhline(0, color=RULE, lw=0.6, zorder=0)
    ax.set_ylim(-0.12, 1.08)
    ax.set_yticks([0, 0.5, 1])
    ax.text(16, 0.86, "launchable build", color=INK, fontsize=8, ha="center")
    ax.text(16, 0.07, "patch", color=INK, fontsize=8, ha="center")
    ax.plot([9.3, 10.6], [0.885, 0.885], color=LATE, lw=1.6)
    ax.plot([12.7, 14.0], [0.095, 0.095], color=PROG, lw=1.6)
    ax.text(0, 1.16, "How much of the launch token survives", transform=ax.transAxes, fontsize=8.5, weight="bold", va="bottom")
    ax.text(0, 1.04, "cosine similarity to the unmodified model's state", transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")
    ax = axes[1]
    ax.plot(x, a["norm"]["host"], color=CTRL, lw=1.6)
    ax.plot(x, a["norm"]["patch"], color=PROG, lw=1.6)
    ax.plot(x, a["norm"]["late"], color=LATE, lw=1.6, ls=(0, (3, 1.6)))
    ax.set_yscale("log")
    ax.set_ylim(0.4, 6e4)
    ax.text(33.2, a["norm"]["patch"][20], "patch", color=INK, fontsize=8, va="center", ha="left", clip_on=False)
    ax.text(16, 30, "as shipped (grey) and\nlaunchable build (dashed)", color=INK, fontsize=8, va="bottom", ha="center")
    ax.text(0, 1.16, "How large the stream is at that token", transform=ax.transAxes, fontsize=8.5, weight="bold", va="bottom")
    ax.text(0, 1.04, "vector length after each layer, log scale", transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")
    for ax in axes:
        ax.set_xlim(0, 32)
        ax.set_xticks([0, 8, 16, 24, 32])
        ax.set_xlabel("layer", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    save(fig, "blind")


# ------------------------------------------------------------------ Figure 6: the two designs
def fig_design():
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.3), gridspec_kw={"wspace": 0.06})
    for ax, late in zip(axes, (False, True)):
        blank(ax, (0, 10), (0, 10))
        col = LATE if late else PROG
        tint = LATE_TINT if late else PROG_TINT
        ax.text(0.1, 9.65, "The launchable build" if late else "The patch", weight="bold", fontsize=9, va="center")
        ax.text(0.1, 9.05, "computes at layer 0, announces at layer 31" if late else "computes and announces at layer 0", color=MUTED, va="center")
        ys = {0: 0.9, 1: 2.3, 2: 3.7, 3: 5.1, 4: 6.5}
        names = ["layer 0", "layers 1–28", "layer 29", "layer 30", "layer 31"]
        for k, name in enumerate(names):
            edited = (k == 0) or (late and k >= 2)
            box(ax, 0.1, ys[k], 2.3, 1.0, name, fc=tint if edited else "white", ec=col if edited else RULE, size=8, r=0.08)
        box(ax, 0.1, 7.9, 2.3, 0.7, "next token", fc=CTRL_TINT, ec=RULE, size=8, r=0.08)
        for k in range(4):
            arrow(ax, (1.25, ys[k] + 1.0), (1.25, ys[k + 1]), color=MUTED, lw=0.6)
        arrow(ax, (1.25, ys[4] + 1.0), (1.25, 7.9), color=MUTED, lw=0.6)
        tx = 2.75
        if not late:
            ax.text(tx, ys[0] + 0.5, "the head writes the next symbol's\nembedding, 20,000 long", va="center", fontsize=8)
            ax.text(tx, (ys[1] + ys[3]) / 2 + 0.5, "the stream is normally about 3 here,\nso every later layer sees only the\nwrite: the position is hidden", va="center", fontsize=8, color=PROG)
            ax.text(tx, ys[4] + 0.5, "unchanged", va="center", fontsize=8, color=MUTED)
            ax.text(tx, 8.25, "decided by the write", va="center", fontsize=8)
        else:
            ax.text(tx, ys[0] + 0.5, "the head writes two small numbers on\nreserved directions: index, and 0.5", va="center", fontsize=8)
            ax.text(tx, ys[1] + 0.5, "those directions are removed from\nevery other writer, in every layer", va="center", fontsize=8, color=LATE)
            ax.text(tx, ys[2] + 0.5, "relay neuron: squares the reference", va="center", fontsize=8)
            ax.text(tx, ys[3] + 0.5, "relay neuron: squares it again", va="center", fontsize=8)
            ax.text(tx, ys[4] + 0.5, "staircase of neuron pairs: index $\\to$\nthat symbol's embedding, 20,000 long", va="center", fontsize=8)
            ax.text(tx, 8.25, "decided by the announcer", va="center", fontsize=8)
    save(fig, "design")


# ------------------------------------------------------------------ Figure 7: who solves which size
def fig_sizes():
    base, lora = night("baseline"), night("lora")
    sizes = [3, 4, 5, 6, 7, 8, 10]
    fig, ax = plt.subplots(figsize=(W, 1.75))
    blank(ax, (-5.6, len(sizes)), (-0.2, 4.1))
    for j, n in enumerate(sizes):
        ax.text(j + 0.5, 3.75, f"{n}", ha="center", va="center", fontsize=8.5, weight="bold")
        ax.text(j + 0.5, 3.35, f"{2**n - 1:,}", ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.text(-0.15, 3.75, "disks", ha="right", va="center", fontsize=8.5, weight="bold")
    ax.text(-0.15, 3.35, "moves in the solution", ha="right", va="center", fontsize=7.5, color=MUTED)

    def cell(j, row, text, ok):
        fc = {True: "#e4f1e4", False: "#f7dede", None: "white"}[ok]
        ec = {True: "#4c8a4c", False: "#b84a4a", None: RULE}[ok]
        box(ax, j + 0.06, 2.05 - row * 1.0 + 0.08, 0.88, 0.78, text, fc=fc, ec=ec, size=8, r=0.08, color=INK if ok is not None else MUTED)

    prompted = {3: (1, 1)}
    for n in (4, 5, 6, 7):
        rs = [r for r in base if r["n"] == n]
        prompted[n] = (sum(r["solved"] for r in rs), len(rs))
    prompted[8] = (0, 1)
    tuned = {r["n"]: r["solved"] for r in lora["results"]}
    labels = [("Prompted with worked examples", CTRL), ("Fine-tuned on 1–6 disks (LoRA)", INK), ("Patch: no examples, no training", PROG)]
    for row, (lab, c) in enumerate(labels):
        ax.add_patch(Rectangle((-5.55, 2.05 - row + 0.37), 0.2, 0.2, fc=c, ec="none"))
        ax.text(-5.2, 2.05 - row + 0.47, lab, ha="left", va="center", fontsize=8)
    for j, n in enumerate(sizes):
        if n in prompted:
            s, of = prompted[n]
            cell(j, 0, f"{s} of {of}", s == of)
        else:
            cell(j, 0, "–", None)
        if n in tuned:
            cell(j, 1, "solved" if tuned[n] else "fails", tuned[n])
        else:
            cell(j, 1, "–", None)
        cell(j, 2, "exact", True)
    save(fig, "sizes")


if __name__ == "__main__":
    for f in (fig_loop, fig_tape, fig_head, fig_cost, fig_blind, fig_design, fig_sizes):
        f()
        print("wrote", f.__name__)
