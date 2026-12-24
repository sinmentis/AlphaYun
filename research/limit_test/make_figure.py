#!/usr/bin/env python3
"""Win probability against energy share for several limits K on counters in a row: solved points against the law
(Theorems L and L0 of ../COUNTER_LIMITS.md, called Law KL in the frozen test).
Run: OMP_NUM_THREADS=1 python make_figure.py. Writes fig_limits.svg and fig_limits.png beside this file, in the style of
../paper/figures/fig1_law_vs_share. Example game: top attack cost 2, free counters, the same limit K for both players, no part of
the 24 test settings. The values of K are examples of a parameter."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
from core import HERE, check, sweep, two_sided
from laws import law

STOCK, COST = 240, 2
CASES = [(None, "no limit", "o"), (3, "3", "s"), (1, "1", "D"), (0, "0  (no counters)", "^")]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]                  # one hue, light to dark: a stricter limit is darker
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
    "mathtext.fontset": "custom", "mathtext.it": "Helvetica:italic", "mathtext.rm": "Helvetica",
    "axes.edgecolor": AXIS, "axes.linewidth": .8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "grid.color": GRID, "grid.linewidth": .7, "legend.frameon": True, "legend.framealpha": 1, "legend.edgecolor": "white",
    "legend.fancybox": False, "legend.labelcolor": INK, "legend.title_fontsize": 9, "lines.solid_capstyle": "round",
    "svg.hashsalt": "alphayun"})

def solved(q):
    """win probability of player 1 on the line n+m=STOCK, both starting with no counters used"""
    if q[4] is None:                                                 # both unlimited: endless mutual countering is possible,
        U, L, t, e = two_sided(q, STOCK, nmax=400)                   # so look at the bracket below as in every other case
    else:
        U, L, t, e = two_sided(q, STOCK)
    n = np.arange(STOCK+1); w = (U-L)[n, STOCK-n].max()/2; V = (U+L)/2
    print(q, "sweeps", t, "distance of the bounds on this line %.1e" % w, "gap %.1e" % (check(q, STOCK, V)[0].max()/2))
    assert w < 1e-6
    return (1+V[n, STOCK-n, 0, 0])/2

fig, ax = plt.subplots(figsize=(6.3, 4.4), layout="constrained")
z = np.linspace(0, 1, 2001); keys = []; step = 12
for j, (K, name, mark) in enumerate(CASES):
    q = (COST, 0, COST, 0, K, K); P = solved(q)
    if K == 0: ax.plot([0, .5, .5, 1], [0, 0, 1, 1], color=RAMP[j], lw=1.6, zorder=2)
    else: ax.plot(z, [law(x, 1-x, q) for x in z], color=RAMP[j], lw=1.6, zorder=2)
    n = np.arange(3*j, STOCK+1, step)                                # staggered, so that the flat parts show all four
    if K == 0: n = np.union1d(n, [STOCK//2])
    L = np.array([law(int(a), STOCK-int(a), q) for a in range(STOCK+1)])
    print("    K", K, "largest distance from the law on this line, n=m left out: %.4f" % np.delete(abs(P-L), STOCK//2).max())
    ax.plot(n/STOCK, P[n], mark, color=RAMP[j], ms=5.6, mec="white", mew=.7, zorder=3+j, clip_on=False)
    keys.append(Line2D([], [], color=RAMP[j], marker=mark, ms=5.6, mec="white", mew=.7, lw=1.6, label=name))
    y = .13; x = .5 if K == 0 else np.interp(y, [law(x, 1-x, q) for x in z], z)
    ax.annotate("none" if K is None else str(K), (x, y), xytext=(-7, 0), textcoords="offset points", ha="right", va="center", color=INK, fontsize=9)
ax.set(xlim=(-.015, 1.015), ylim=(-.03, 1.03), xlabel="Player 1's share of the total energy,  $n/(n+m)$", ylabel="Player 1's win probability")
f = FuncFormatter(lambda v, _: "%g" % v)
for a in (ax.xaxis, ax.yaxis): a.set_major_locator(FixedLocator([0, .25, .5, .75, 1])); a.set_major_formatter(f)
ax.grid(True); ax.tick_params(length=0)
ax.legend(handles=keys, title="Counters allowed in a row, $K$", loc="upper left", alignment="left", bbox_to_anchor=(.004, .955), borderaxespad=0, labelspacing=.45)
ax.text(.985, .07, "Points: solved game, total energy %d\nLines: the law (Theorems L and L0)" % STOCK, transform=ax.transAxes, ha="right", va="bottom",
        color=INK2, fontsize=8.5, bbox=dict(boxstyle="square,pad=.25", fc="white", ec="none"))
ax.set_title("A stricter limit on counters makes the energy lead more decisive")
for e in ("svg", "png"): fig.savefig(os.path.join(HERE, "fig_limits."+e), dpi=200, metadata={"Date": None} if e == "svg" else None)
