"""
RAG Chunking Methods - Visualization
Generates comparison charts for all 7 chunking methods
Requires: matplotlib, numpy
Install: pip install matplotlib numpy
"""

import matplotlib
matplotlib.use('TkAgg')   # change to 'TkAgg' if Qt5 is not installed

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ─── Data from evaluation results ────────────────────────────────────────────
methods = [
    "Fixed-size",
    "Sentences",
    "Paragraphs",
    "Semantic",
    "Sliding\nWindow",
    "Recursive",
    "Topic/\nStructure",
]

nb_chunks   = [799,   670,   772,   1674,  799,   1041,  447  ]
avg_length  = [499.7, 594.4, 499.1, 232.1, 599.5, 438.6, 882.3]
std_length  = [2.2,   601.7, 709.6, 1250.3, 5.7,  68.8,  1053.2]
sim_intra   = [0.0648,0.0856,0.0612,0.0508,0.0660,0.0649,0.0785]
sim_inter   = [0.0635,0.0715,0.0485,0.0539,0.0641,0.0633,0.0664]
recall_k    = [0.2222,0.2222,0.1444,0.0778,0.5833,0.1556,0.1444]
precision_k = [0.1333,0.1333,0.0867,0.0467,0.3467,0.0933,0.0867]
f1_score    = [0.1667,0.1667,0.1083,0.0583,0.4349,0.1167,0.1083]
composite   = [0.2401,0.2414,0.1923,0.1487,0.4662,0.1982,0.1922]

x    = np.arange(len(methods))
BEST = 4   # index of Sliding Window (best method)

# ─── Color palette ────────────────────────────────────────────────────────────
C_BLUE   = "#378ADD"
C_GREEN  = "#1D9E75"
C_CORAL  = "#D85A30"
C_AMBER  = "#BA7517"
C_PURPLE = "#7F77DD"
C_GRAY   = "#888780"
C_PINK   = "#D4537E"

BAR_ALPHA   = 0.82
BEST_EDGE   = "#222"
BEST_LW     = 1.6
GRID_COLOR  = "#e8e6e0"
BG_COLOR    = "#fafafa"
TEXT_COLOR  = "#2c2c2a"
MUTED_COLOR = "#888780"

bar_colors = [C_CORAL if i == BEST else C_GRAY for i in range(len(methods))]

# ─── Figure layout ────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14), facecolor=BG_COLOR)
fig.suptitle(
    "RAG Chunking Methods — Comparative Evaluation",
    fontsize=17, fontweight="bold", color=TEXT_COLOR, y=0.98
)

gs = GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.38)

# ─── Helper functions ─────────────────────────────────────────────────────────
def style_ax(ax, title, ylabel="", xlabel=""):
    ax.set_facecolor(BG_COLOR)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d0cec8")
    ax.tick_params(colors=MUTED_COLOR, labelsize=8.5)
    ax.yaxis.label.set_color(MUTED_COLOR)
    ax.xaxis.label.set_color(MUTED_COLOR)
    ax.set_title(title, fontsize=11, fontweight="bold", color=TEXT_COLOR, pad=8)
    if ylabel: ax.set_ylabel(ylabel, fontsize=9, color=MUTED_COLOR)
    if xlabel: ax.set_xlabel(xlabel, fontsize=9, color=MUTED_COLOR)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)

def add_value_labels(ax, bars, fmt="{:.3f}", offset=0.003):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            fmt.format(h),
            ha="center", va="bottom",
            fontsize=7.5, color=TEXT_COLOR
        )

def highlight_best(ax, bars, best_idx):
    bars[best_idx].set_edgecolor(BEST_EDGE)
    bars[best_idx].set_linewidth(BEST_LW)

# ─── 1. Composite Score (full-width top row) ──────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
bars = ax1.bar(x, composite, color=bar_colors, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax1, bars, BEST)
add_value_labels(ax1, bars, "{:.4f}")
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=9)
ax1.set_ylim(0, max(composite) * 1.22)
style_ax(ax1, "Composite Score  (0.30×Recall + 0.30×Precision + 0.20×F1 + 0.10×Intra + 0.10×(1−Inter))", "Score")
best_patch  = mpatches.Patch(facecolor=C_CORAL, alpha=BAR_ALPHA, edgecolor=BEST_EDGE, lw=BEST_LW, label="Best method (Sliding Window)")
other_patch = mpatches.Patch(facecolor=C_GRAY,  alpha=BAR_ALPHA, label="Other methods")
ax1.legend(handles=[best_patch, other_patch], fontsize=8.5, loc="upper right",
           framealpha=0.9, edgecolor="#ccc")

# ─── 2. Recall@5 ─────────────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
bars = ax2.bar(x, recall_k, color=C_BLUE, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax2, bars, BEST)
add_value_labels(ax2, bars)
ax2.set_xticks(x)
ax2.set_xticklabels(methods, fontsize=7.5)
ax2.set_ylim(0, max(recall_k) * 1.25)
style_ax(ax2, "Recall@5", "Recall")

# ─── 3. Precision@5 ──────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
bars = ax3.bar(x, precision_k, color=C_GREEN, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax3, bars, BEST)
add_value_labels(ax3, bars)
ax3.set_xticks(x)
ax3.set_xticklabels(methods, fontsize=7.5)
ax3.set_ylim(0, max(precision_k) * 1.25)
style_ax(ax3, "Precision@5", "Precision")

# ─── 4. F1-score ─────────────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 2])
bars = ax4.bar(x, f1_score, color=C_CORAL, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax4, bars, BEST)
add_value_labels(ax4, bars)
ax4.set_xticks(x)
ax4.set_xticklabels(methods, fontsize=7.5)
ax4.set_ylim(0, max(f1_score) * 1.25)
style_ax(ax4, "F1-score", "F1")

# ─── 5. Number of chunks ─────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 0])
bars = ax5.bar(x, nb_chunks, color=C_AMBER, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax5, bars, BEST)
add_value_labels(ax5, bars, "{:.0f}", offset=10)
ax5.set_xticks(x)
ax5.set_xticklabels(methods, fontsize=7.5)
ax5.set_ylim(0, max(nb_chunks) * 1.2)
style_ax(ax5, "Number of chunks", "Count")

# ─── 6. Average chunk length ─────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 1])
bars = ax6.bar(x, avg_length, color=C_PURPLE, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax6, bars, BEST)
add_value_labels(ax6, bars, "{:.0f}", offset=8)
ax6.set_xticks(x)
ax6.set_xticklabels(methods, fontsize=7.5)
ax6.set_ylim(0, max(avg_length) * 1.2)
style_ax(ax6, "Average chunk length (chars)", "Chars")

# ─── 7. Intra vs Inter similarity ────────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 2])
width = 0.32
bars_intra = ax7.bar(x - width/2, sim_intra, width, color=C_PINK, alpha=BAR_ALPHA, label="Intra-sim", zorder=3)
bars_inter = ax7.bar(x + width/2, sim_inter, width, color=C_GRAY, alpha=BAR_ALPHA, label="Inter-sim", zorder=3)
highlight_best(ax7, bars_intra, BEST)
highlight_best(ax7, bars_inter, BEST)
ax7.set_xticks(x)
ax7.set_xticklabels(methods, fontsize=7.5)
ax7.set_ylim(0, max(max(sim_intra), max(sim_inter)) * 1.3)
style_ax(ax7, "Intra vs Inter similarity", "Cosine similarity")
ax7.legend(fontsize=8, framealpha=0.9, edgecolor="#ccc")

# ─── Show & Save ─────────────────────────────────────────────────────────────
plt.tight_layout()
plt.savefig("chunking_comparison.png", dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
print("Saved → chunking_comparison.png")
plt.show()
