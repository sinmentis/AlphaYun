"""
Draws best_strategy.png, the picture in the README: exact best play in the game of the original
report. Run it from the root of the repository: python imgs/best_strategy.py
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # run without installation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src.model.cli import EXAMPLES
from src.model.exact import solve

INK, SOFT, LINE = "#191919", "#666666", "#dddddd"
KINDS = {"Charge": "#257de0", "Attack": "#f47230", "Defend": "#00b894"}

rule = EXAMPLES["report"]
solution = solve(rule)
assert solution.exploitability.max() < 1e-9

L, n = rule.level, rule.n_max_energy + 1
x = [0] + [1.6 + i for i in range(L)] + [2.2 + L + i for i in range(L)]  # small gaps between the three kinds
colors = [c for c, k in zip(KINDS.values(), (1, L, L)) for _ in range(k)]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"]})
fig, axs = plt.subplots(n, n, figsize=(11, 10.6), sharex=True, sharey=True)
for own in range(n):
    for other in range(n):
        ax, s = axs[own, other], rule.encode_state(own, other)
        ax.bar(x, solution.policy[s], width=.8, color=colors, zorder=2)
        ax.text(.97, .95, f"win {(1 + solution.value[s]) / 2:.0%}", transform=ax.transAxes, ha="right", va="top",
                fontsize=10, color=INK)
        ax.set(xticks=x, ylim=(0, 1), yticks=[0, .5, 1], yticklabels=["0", "50%", "100%"])
        ax.set_xticklabels(["C"] + [str(i + 1) for i in range(L)] * 2)
        ax.tick_params(length=0, labelsize=8.5, labelcolor=SOFT, labelbottom=True)
        ax.grid(axis="y", color=LINE, linewidth=.7, zorder=0)
        for side in ax.spines:
            ax.spines[side].set_visible(side == "bottom")
        ax.spines["bottom"].set_color(LINE)
        if own == 0:
            ax.set_title(f"opponent has {other}", fontsize=10.5, color=INK, pad=8)
        if other == 0:
            ax.set_ylabel(f"you have {own}", fontsize=10.5, color=INK, labelpad=6)
fig.suptitle("How often to charge, attack and defend, for every pair of energies", x=.055, y=.985, ha="left",
             fontsize=15, color=INK)
fig.legend(handles=[Patch(color=c, label=k) for k, c in KINDS.items()], loc="upper left", bbox_to_anchor=(.047, .965),
           ncols=3, frameon=False, fontsize=10.5, labelcolor=INK, handlelength=1, handleheight=1)
fig.text(.945, .948, "C = charge; 1, 2, 3 = level of the attack or defence", ha="right", va="center", fontsize=10, color=SOFT)
fig.subplots_adjust(left=.085, right=.985, top=.895, bottom=.035, wspace=.12, hspace=.32)
fig.savefig(HERE / "best_strategy.png", dpi=140, facecolor="white")
