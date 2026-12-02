"""Two clean Method architecture figures."""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "report", "figures")

BLUE = "#002452"
GOLD = "#A67C00"
LIGHT = "#E8EEF7"
WHITE = "#FFFFFF"
GRAY = "#334155"
DASH = "#3D5A80"


def box(ax, xy, w, h, text, fc=LIGHT, ec=BLUE, fontsize=14):
    x, y = xy
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.8, edgecolor=ec, facecolor=fc, zorder=2,
    ))
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        color=BLUE, fontweight="bold", zorder=3, linespacing=1.5,
    )


def arrow(ax, p, q, color=BLUE, lw=2.4):
    ax.annotate(
        "", xy=q, xytext=p,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw),
        zorder=1,
    )


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white", pad_inches=0.25)
    plt.close(fig)
    print("wrote", path)


def make_supervised():
    fig, ax = plt.subplots(figsize=(12.5, 3.4), dpi=220)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        6.25, 3.05,
        "(A) Supervised path — baseline, C1 oversampling, loss reweighting",
        ha="center", va="center", fontsize=15, fontweight="bold", color=BLUE,
    )

    y, h = 0.95, 1.65
    box(ax, (0.35, y), 2.4, h, "Input frame\nRGB\n352×352", fc=WHITE)
    box(ax, (3.25, y), 2.55, h, "EfficientNet-B0\nencoder\n(~6.25M)")
    box(ax, (6.3, y), 2.55, h, "U-Net\ndecoder")
    box(ax, (9.4, y), 2.7, h, "Soft mask ŷ\n[0, 1]\n(sigmoid)", fc=WHITE)

    cy = y + h / 2
    arrow(ax, (2.75, cy), (3.25, cy))
    arrow(ax, (5.8, cy), (6.3, cy))
    arrow(ax, (8.85, cy), (9.4, cy))

    ax.text(
        6.25, 0.4,
        "U-Net skip connections link encoder features to the decoder.   "
        r"Labeled loss: $\mathcal{L}_{\mathrm{str}}=\mathcal{L}_{\mathrm{wBCE}}+\mathcal{L}_{\mathrm{wIoU}}$",
        ha="center", va="center", fontsize=13, color=GRAY,
    )
    save(fig, "arch_unet_supervised.jpg")


def make_mean_teacher():
    fig, ax = plt.subplots(figsize=(11.5, 5.0), dpi=220)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        5.75, 4.65,
        "(B) Mean Teacher — C2 (ColonDB), C3 (+ MC Dropout), in-domain 50/50",
        ha="center", va="center", fontsize=15, fontweight="bold", color=BLUE,
    )

    # Shared unlabeled on left, spanning both rows
    box(ax, (0.35, 1.35), 2.3, 2.5,
        "Unlabeled\nimages\n(+ flips)", fc=WHITE, ec=DASH, fontsize=14)

    # Student row (top)
    box(ax, (3.3, 2.85), 2.5, 1.25, "Student fθ\n(trainable)", fontsize=14)
    box(ax, (6.4, 2.85), 2.3, 1.25, "Student\npred map", fc=WHITE, fontsize=14)

    # Teacher row (bottom)
    box(ax, (3.3, 1.15), 2.5, 1.25, "Teacher fθ′\n(no grad)", fc="#EEF3FA", ec=DASH, fontsize=14)
    box(ax, (6.4, 1.15), 2.3, 1.25, "Teacher\npred map", fc=WHITE, ec=DASH, fontsize=14)

    # Consistency on the right, vertically centered
    box(ax, (9.2, 1.7), 2.0, 1.8, "L_cons\n(MSE)", fc=WHITE, ec=GOLD, fontsize=14)

    # Arrows: unlabeled -> student / teacher
    arrow(ax, (2.65, 3.47), (3.3, 3.47), color=DASH)
    arrow(ax, (2.65, 1.77), (3.3, 1.77), color=DASH)

    # student/teacher -> their preds
    arrow(ax, (5.8, 3.47), (6.4, 3.47))
    arrow(ax, (5.8, 1.77), (6.4, 1.77), color=DASH)

    # preds -> L_cons
    arrow(ax, (8.7, 3.47), (10.2, 3.2), color=GOLD)
    arrow(ax, (8.7, 1.77), (10.2, 2.0), color=GOLD)

    # EMA arrow student -> teacher (between the two rows, left side of those boxes)
    ax.annotate(
        "",
        xy=(4.55, 2.4), xytext=(4.55, 2.85),
        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.2),
        zorder=1,
    )
    ax.text(4.75, 2.62, "EMA", fontsize=12, color=BLUE, ha="left", va="center",
            fontweight="bold")

    ax.text(
        5.75, 0.7,
        "Top row = flip-view 1 through student.   "
        "Bottom row = flip-view 2 through teacher.   "
        "Gold arrows = predictions into L_cons.",
        ha="center", va="center", fontsize=12, color=GRAY,
    )
    ax.text(
        5.75, 0.3,
        r"EMA α = 0.99 (student → teacher only).   "
        r"Student also gets labeled $\mathcal{L}_{\mathrm{str}}$.   "
        r"$\mathcal{L}=\mathcal{L}_{\mathrm{str}}+\lambda(e)\mathcal{L}_{\mathrm{cons}}$ "
        r"(λ: 0→0.1 / 5 epochs).   "
        "C3: keep lowest-variance 50% teacher pixels.   Backbone = (A).",
        ha="center", va="center", fontsize=11.5, color=GRAY,
    )
    save(fig, "arch_unet_mt.jpg")


if __name__ == "__main__":
    make_supervised()
    make_mean_teacher()
