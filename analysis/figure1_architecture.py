"""Figure 1: block-level DSBA schematic (no data). Run: python figure1_architecture.py
Writes ../manuscript/figures/fig1_architecture.{png,pdf}."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manuscript", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})

C_Q, C_LOC, C_BAN, C_OFF, C_BOX = "#d62728", "#1f77b4", "#ff7f0e", "#e6e6e6", "#f4f4f4"
n, qi = 12, 6
sel_far = [1, 10]                       # bandit-selected distant blocks for query block qi (illustrative)

fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.set_xlim(0, 15.2)
ax.set_ylim(0, 7.2)
ax.axis("off")

# (a) key blocks row
x0, y_key, w, h = 0.6, 4.6, 0.62, 0.62
ax.text(x0, 6.75, "(a) Block selection for one query block", fontsize=9, weight="bold")
ax.text(x0, y_key + h + 0.18, "key blocks  j = 0 … n−1  (b = 64 tokens each)", fontsize=7.5, color="#555555")
for j in range(n):
    if abs(j - qi) <= 1:
        c = C_LOC
    elif j in sel_far:
        c = C_BAN
    else:
        c = C_OFF
    ax.add_patch(Rectangle((x0 + j * (w + 0.08), y_key), w, h, fc=c, ec="white", lw=1))
    ax.text(x0 + j * (w + 0.08) + w / 2, y_key + h / 2, str(j), ha="center", va="center", fontsize=6.5,
            color="white" if c != C_OFF else "#777777")

# query block
yq = 2.55
qx = x0 + qi * (w + 0.08)
ax.add_patch(Rectangle((qx, yq), w, h, fc=C_Q, ec="white"))
ax.text(qx + w / 2, yq - 0.22, f"query block i", ha="center", va="top", fontsize=7.5, color=C_Q)
for j in list(range(qi - 1, qi + 2)) + sel_far:
    kx = x0 + j * (w + 0.08) + w / 2
    col = C_LOC if abs(j - qi) <= 1 else C_BAN
    ax.add_patch(FancyArrowPatch((qx + w / 2, yq + h), (kx, y_key), arrowstyle="-|>", mutation_scale=7,
                                 color=col, lw=1.0, connectionstyle="arc3,rad=0.0"))

# legend
ly = 1.25
for k, (c, lab) in enumerate([(C_LOC, "local window W(i), |i − j| ≤ w (fixed)"),
                              (C_BAN, "distant blocks S(i) chosen by the bandit (top-UCB)"),
                              (C_OFF, "not attended")]):
    ax.add_patch(Rectangle((x0, ly - k * 0.42), 0.3, 0.26, fc=c, ec="none"))
    ax.text(x0 + 0.42, ly - k * 0.42 + 0.13, lab, va="center", fontsize=7.5)

# (b) bandit loop
bx = 9.2
ax.text(bx, 6.75, "(b) Per-head bandit loop", fontsize=9, weight="bold")


def box(y, txt, fc=C_BOX):
    ax.add_patch(FancyBboxPatch((bx, y), 4.6, 0.9, boxstyle="round,pad=0.04,rounding_size=0.08", fc=fc, ec="#999999", lw=0.8))
    ax.text(bx + 2.3, y + 0.45, txt, ha="center", va="center", fontsize=6.9)


box(5.45, "context  c_ij = [φ(j − i); 1]\n(signed block-distance buckets)")
box(4.05, "UCB score  p_ij = θ_hᵀc_ij + β_t·width\nkeep top k − |W(i)| distant blocks")
box(2.65, "block-sparse attention over k·b keys\n(forward pass)")
box(1.25, "backward hook: r_ij = Σ|P·∂L/∂P|\ndiscounted update of A_h, b_h")
for y1, y2 in [(5.45, 4.95), (4.05, 3.55), (2.65, 2.15)]:
    ax.add_patch(FancyArrowPatch((bx + 2.3, y1), (bx + 2.3, y2), arrowstyle="-|>", mutation_scale=8, color="#555555", lw=1))
ax.add_patch(FancyArrowPatch((bx + 4.68, 1.7), (bx + 4.68, 4.5), arrowstyle="-|>", mutation_scale=8, color="#555555", lw=1,
                             connectionstyle="arc3,rad=0.45"))
ax.text(bx + 5.45, 3.1, "next\nstep", fontsize=7, color="#555555", ha="left", va="center")

fig.savefig(os.path.join(OUT, "fig1_architecture.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig1_architecture.pdf"), bbox_inches="tight")
print("ok")
