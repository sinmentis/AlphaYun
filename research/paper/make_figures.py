#!/usr/bin/env python3
"""Make the four figures of the paper (PNG at 200 dpi and SVG) in figures/, in about 15 seconds.

Run:  OMP_NUM_THREADS=1 python research/paper/make_figures.py      (needs numpy, scipy, matplotlib)

Read from stored results
  Fig 2  ../law_test/results.csv (frozen test, stocks 60, 120, 240) and supplement_480.csv (added later, not part of
         the frozen rule), checked here against the solved states in ../law_test/states/
  Fig 4  ../audit/reproduce_audit_results.json
Computed here, because the stored files do not hold the whole curves
  Fig 1  (c,d) = (3,0), (3,1), (3,2), (3,3) for both players, stock 240, solver ../law_test/solve.c
  Fig 3  (3,1) for both players, stock 240. With the weaker attack: ../law_test/solve.c. Without it: ../mechanism/mech.c
Both solvers are C files used through libraries beside their sources. The libraries and the solved states are not under
version control: a missing library is compiled here (needs cc); without the states the check of Fig 2 is skipped, with
a message.

Certificates. Each solved win probability P comes with an upper and a lower bound, obtained by iterating the one-round
operator from above and from below (law_test/lib.py start() gives the proved starting bounds). The arithmetic is ordinary
double precision, not interval arithmetic. The distance of the two bounds is the duality gap, in units of win probability. The script stops if a
plotted state has a gap above 1e-6 (MAX_GAP). In Fig 4 the regrets come from best responses that were certified in the
audit; the script checks the stored residual. Two numbers in Fig 4 are not certified and are drawn differently: the
published metric, and a score sampled from simulated games.
"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import csv, glob, json, re, subprocess, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

HERE = Path(__file__).resolve().parent
RESEARCH, OUT = HERE.parent, HERE / "figures"
sys.path[:0] = [str(RESEARCH / "law_test"), str(RESEARCH / "mechanism")]
for src, so in (("law_test/solve.c", "law_test/solve.so"), ("mechanism/mech.c", "mechanism/libmech.dylib")):
    if not (RESEARCH / so).exists():
        subprocess.check_call(["cc", "-O2", "-shared", "-fPIC", "-o", str(RESEARCH / so), str(RESEARCH / src), "-lm"])
import lib      # law_test: certified solver for the game with a weaker attack, and the law
import mech     # mechanism: solver that can also leave the weaker attack out

MAX_GAP = 1e-6
STOCK = 240

# ------------------------------------------------------------------ style
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b4b4b4"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]      # ordered shades of one hue, light to dark
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
    "mathtext.fontset": "custom", "mathtext.it": "Helvetica:italic", "mathtext.rm": "Helvetica",
    "axes.edgecolor": AXIS, "axes.linewidth": .8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "grid.color": GRID, "grid.linewidth": .7, "legend.frameon": True, "legend.framealpha": 1, "legend.edgecolor": "white", "legend.fancybox": False, "legend.labelcolor": INK,
    "legend.title_fontsize": 9, "lines.solid_capstyle": "round", "svg.hashsalt": "alphayun"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    fig.savefig(OUT / f"{name}.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)


def certified(gap, what):
    if not np.max(gap) < MAX_GAP:
        raise SystemExit(f"{what}: gap {np.max(gap):.1e} is above {MAX_GAP:.0e}, not plotted")
    print(f"  {what}: {np.size(gap)} states, largest gap {np.max(gap):.1e}")


# ------------------------------------------------------------------ solved curves
def with_weak(q, s=STOCK):
    """Solved win probability of player 1 at all states n+m=s (cap s), n=0..s, and the law there. q=(c1,d1,c2,d2)."""
    hi, lo = lib.start(s, q)
    hi, lo, _, _ = lib.bracket(s, q, tol=1e-9, maxit=3000, hi=hi, lo=lo)
    n, m = lib.grid(s)
    k = n + m == s
    certified((hi - lo)[k] / 2, f"c,d = {q}, stock {s}")
    return (1 + (hi + lo)[k] / 2) / 2, lib.law(q, n[k], m[k])


def without_weak(c, d, s=STOCK):
    """The same without the weaker attack, equal costs."""
    p = mech.P(s, [mech.ABSENT, c], d)
    n, m = np.mgrid[0:s + 1, 0:s + 1]
    k = n + m == s
    hi, lo, _, info = mech.bracket_on(p, p, k, wtol=1e-9, chunk=20, maxit=400, smax=s + 12)
    # every matrix game along the way is solved up to info["gap"] (in units of V)
    certified((hi - lo)[k] / 2 + info["gap"], f"c,d = {(c, d, c, d)}, stock {s}, no weaker attack")
    return (1 + (hi + lo)[k] / 2) / 2


def law_equal_costs(z, c, d):
    """The law against player 1's share z for equal costs, on a fine grid."""
    return lib.law((c, d, c, d), z, 1 - z)


NOTE = dict(color=INK2, fontsize=8.5, linespacing=1.4, bbox=dict(boxstyle="square,pad=.2", fc="white", ec="none"))


def share_axes(ax):
    ax.set(xlim=(-.015, 1.015), ylim=(-.03, 1.03), xlabel="Player 1's share of the total energy,  $n/(n+m)$",
           ylabel="Player 1's win probability")
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.grid(True)
    ax.tick_params(length=0)


def fig1():
    print("Fig 1")
    fig, ax = plt.subplots(figsize=(6.3, 4.4), layout="constrained")
    share_axes(ax)
    z = np.linspace(0, 1, 4001)
    names, shapes, step = ["0  (free counter)", "1/3", "2/3", "1  (winner takes all)"], "osD^", 12
    keys = []
    for d in range(4):
        P, L = with_weak((3, d, 3, d))
        print(f"    largest distance from the law on this line {np.abs(P - L).max():.4f}")
        if d < 3:
            ax.plot(z, law_equal_costs(z, 3, d), color=RAMP[d], lw=1.6, zorder=2)
        else:
            ax.plot([0, .5, .5, 1], [0, 0, 1, 1], color=RAMP[d], lw=1.6, zorder=2)
        n = np.arange(3 * d, STOCK + 1, step)                 # staggered, so that the flat parts show all four
        if d == 3:
            n = np.union1d(n, [STOCK // 2])                   # the tie n = m
        ax.plot(n / STOCK, P[n], shapes[d], color=RAMP[d], ms=5.6 if d != 3 else 6.2, mec="white", mew=.7, zorder=3 + d,
                clip_on=False)
        keys.append(Line2D([], [], color=RAMP[d], marker=shapes[d], ms=5.6, mec="white", mew=.7, lw=1.6, label=names[d]))
        x = [.155, .3275, .431, .5][d]
        ax.annotate(["0", "1/3", "2/3", "1"][d], (x, .155), xytext=(-6, 0), textcoords="offset points", ha="right",
                    va="center", color=INK, fontsize=9)
    ax.legend(handles=keys, title="Counter cost / attack cost, $d/c$", loc="upper left", alignment="left",
              bbox_to_anchor=(.004, .955), borderaxespad=0, labelspacing=.45)
    ax.text(.985, .07, "Points: solved game, total energy 240\nLines: the limit law", transform=ax.transAxes,
            ha="right", va="bottom", **NOTE)
    ax.set_title("Dearer counters turn a proportional contest into winner-takes-all")
    save(fig, "fig1_law_vs_share")


def fig2():
    print("Fig 2")
    stocks = [60, 120, 240, 480]
    rows = {}
    for f in ("results.csv", "supplement_480.csv"):
        with open(RESEARCH / "law_test" / f) as fh:
            rows.update({(int(r["idx"]), int(r["M"])): r for r in csv.DictReader(fh)})
    E = np.array([[float(rows[k, M]["E_max"]) for M in stocks] for k in range(40)])
    certified([[float(rows[k, M]["bracket_shell"]) for M in stocks] for k in range(40)], "worst gap per setting and stock")
    # the stored errors must follow from the stored solutions (single precision) and the law
    have = len(glob.glob(str(RESEARCH / "law_test" / "states" / "M*_*.npz"))) == E.size
    print("    stored errors", "recomputed from the solved states" if have else "NOT recomputed: law_test/states/ is incomplete")
    for k in range(40 if have else 0):
        for j, M in enumerate(stocks):
            r = rows[k, M]
            q = tuple(int(r[c]) for c in ("c1", "d1", "c2", "d2"))
            file, = glob.glob(str(RESEARCH / "law_test" / "states" / f"M{M}_{k:02d}_*.npz"))
            n, m = lib.grid(M)
            s = lib.shell(M)
            again = np.abs(np.load(file)["P"][s].astype(float) - lib.law(q, n[s], m[s])).max()
            assert abs(again - E[k, j]) < 1e-6, (k, M, again, E[k, j])
    med = np.median(E, 0)
    print("    medians", dict(zip(stocks, med.round(4).tolist())), "all 40 fall at every doubling:", bool((np.diff(E) < 0).all()))

    fig, ax = plt.subplots(figsize=(6.3, 4.4), layout="constrained")
    ax.set(xscale="log", yscale="log", xlim=(56, 760), ylim=(.002, .55), xlabel="Total energy of the two players (log scale)",
           ylabel="Largest error of the law (log scale)")
    ax.axvspan(340, 760, color="#f5f5f5", lw=0, zorder=0)
    ax.plot(stocks, E.T, color=GREY, lw=.8, alpha=.75, zorder=2)
    g = np.array([60, 480])
    ax.plot(g, 25 / g, color=INK2, lw=1.3, dashes=(5, 3.5), zorder=3)
    ax.plot(stocks, med, "-o", color=BLUE, lw=2.2, ms=6.5, mec="white", mew=1, zorder=4)
    for x, y in zip(stocks, med):
        ax.annotate(f"{y:.3f}", (x, y), xytext=(5, 5), textcoords="offset points", color=INK, fontsize=8.5, zorder=5,
                    bbox=dict(boxstyle="square,pad=.12", fc="white", ec="none", alpha=.85) if x < 480 else None)
    ax.annotate("Median of\n40 settings", (480, med[-1]), xytext=(11, -6), textcoords="offset points", va="top", color=INK, fontsize=8.5)
    ax.annotate("Guide: falls\nas 1/energy", (480, 25 / 480), xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=8.5)
    ax.annotate("Each grey line:\none setting", (480, E[:, -1].min()), xytext=(8, 0), textcoords="offset points", va="center",
                color=INK, fontsize=8.5, bbox=dict(boxstyle="square,pad=.1", fc="#f5f5f5", ec="none"))
    ax.text(505, .47, "added after the\nfrozen test", ha="center", va="top", color=INK2, fontsize=8.5)
    ax.text(143, .47, "frozen test", ha="center", va="top", color=INK2, fontsize=8.5)
    ax.xaxis.set_major_locator(FixedLocator(stocks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([.003, .01, .03, .1, .3]))
    ax.yaxis.set_minor_locator(NullLocator())
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_minor_formatter(NullFormatter())
    ax.grid(True, axis="y")
    ax.tick_params(length=0)
    ax.set_title("The error falls at every doubling of energy, in all 40 settings")
    save(fig, "fig2_error_vs_stock")


def fig3():
    print("Fig 3")
    P, L = with_weak((3, 1, 3, 1))
    Q = without_weak(3, 1)
    print(f"    largest distance from the law: with {np.abs(P - L).max():.4f}, without {np.abs(Q - L).max():.4f}")
    fig, ax = plt.subplots(figsize=(6.3, 4.4), layout="constrained")
    share_axes(ax)
    z, s = np.arange(STOCK + 1) / STOCK, np.s_[::6]
    ax.plot(np.linspace(0, 1, 4001), law_equal_costs(np.linspace(0, 1, 4001), 3, 1), color=INK2, lw=1.3, zorder=2)
    ax.plot(z, Q, color=ORANGE, lw=1.2, alpha=.6, zorder=3)
    ax.plot(z[s], Q[s], "s", color=ORANGE, ms=5.4, mec="white", mew=.7, zorder=4, clip_on=False)
    ax.plot(z[3::6], P[3::6], "o", color=BLUE, ms=5.6, mec="white", mew=.7, zorder=5, clip_on=False)
    ax.legend(handles=[
        Line2D([], [], color=BLUE, marker="o", ms=5.6, mec="white", mew=.7, lw=0, label="Solved, with the weaker attack"),
        Line2D([], [], color=ORANGE, marker="s", ms=5.4, mec="white", mew=.7, lw=1.2, label="Solved, without it"),
        Line2D([], [], color=INK2, lw=1.3, label="The limit law (Theorem 2)")],
        loc="upper left", bbox_to_anchor=(.004, .955), borderaxespad=0, labelspacing=.5)
    lead = dict(arrowstyle="-", color=AXIS, lw=.8, shrinkA=2, shrinkB=4)
    ax.annotate("with the\nweaker attack", (z[87], P[87]), xytext=(.17, .33), ha="center", va="center", color=INK, fontsize=8.5, arrowprops=lead)
    ax.annotate("without it", (z[108], Q[108]), xytext=(.57, .22), ha="left", va="center", color=INK, fontsize=8.5, arrowprops=lead)
    ax.text(.985, .07, "Same costs in both games: top attack 3,\nits counter 1. Total energy 240", transform=ax.transAxes,
            ha="right", va="bottom", **NOTE)
    ax.set_title("Without the weaker attack the law fails at the same costs")
    save(fig, "fig3_weak_attack")


def fig4():
    print("Fig 4")
    J = json.loads((RESEARCH / "audit" / "reproduce_audit_results.json").read_text())
    bot = J["2_shipped_bot_regret"]
    residual = max(J["checks"]["worst_certificate_residual"], J["1_exact_value_table"]["g=1"]["bracket_width_worst_state"])
    certified(residual, "best responses and game values of the audit (stored residual)")
    old, pm = map(float, re.fullmatch(r"([\d.]+) \+- ([\d.]+)", bot["projects_published_number"]["value"]).groups())
    exact, cut = bot["g=1"], bot["in_the_projects_truncating_environment"]["random_starts"]
    print(f"    published {old} +- {pm}; exact {exact['from_1_1']}, {exact['mean_36_states']}, {exact['worst']}; sampled {cut['score']} (se {cut['se']})")

    fig, (a, b) = plt.subplots(2, 1, figsize=(6.3, 4.5), layout="constrained", height_ratios=[1.0, 3.6], sharex=True)
    fig.get_layout_engine().set(hspace=.08)
    a.barh([0], [old], height=.42, color=ORANGE, zorder=2)
    a.errorbar([old], [0], xerr=[[min(pm, old)], [pm]], color=INK, lw=1.1, capsize=3, zorder=3)
    a.annotate(f"{old:.3f} ± {pm:.3f}", (old + pm, 0), xytext=(6, 0), textcoords="offset points", va="center", color=INK)
    a.set_yticks([0], ["As published\n(3 runs)"])
    a.set_ylim(-.5, .5)
    a.set_title("A.  The project's own metric: mean payoff of its training\n     strategies against the final one, negative means set to 0")

    names = ["Worst starting state", "From the usual start (1,1)", "Average over all 36 starting states",
             "Random starts, games cut short\nby the project's stopping rule"]
    y, v = np.arange(4)[::-1], [exact["worst"], exact["from_1_1"], exact["mean_36_states"], cut["score"]]
    b.barh(y[:3], v[:3], height=.42, color=BLUE, zorder=2)
    b.barh(y[3:], v[3:], height=.42, fc="white", ec=BLUE, lw=1.3, zorder=2)
    for yy, x, t in zip(y, v, ["", "", "", "  or more (a lower bound, from sampled games)"]):
        b.annotate(f"{x:.3f}{t}", (x, yy), xytext=(6, 0), textcoords="offset points", va="center", color=INK,
                   bbox=dict(boxstyle="square,pad=.1", fc="white", ec="none"))
    b.set_yticks(y, names)
    b.set_ylim(-.5, 3.5)
    b.set_title("B.  A different quantity: regret of the published bot, what a best\n     possible opponent gains above the value of the game")
    for ax in (a, b):
        ax.set_xlim(0, .6)
        ax.set_xticks([0, .1, .2, .3, .4, .5, .6], ["0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6"])
        ax.grid(True, axis="x")
        ax.tick_params(length=0)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.spines["bottom"].set_visible(False)
    a.tick_params(axis="x", labelbottom=False)
    b.set_xlabel("Payoff per game (win +1, loss −1, endless play 0)")
    save(fig, "fig4_bot_metric_vs_regret")


if __name__ == "__main__":
    t = time.time()
    OUT.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4):
        f()
    print(f"{time.time() - t:.0f} s, written to {OUT}")
