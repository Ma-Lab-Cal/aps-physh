"""Fig. 4 of the paper: rise and decline of concepts.
(a) Decline time over rise time for the concepts with a completed cycle, on a logarithmic axis.
    Solid line: equal durations. Dashed line: the median ratio.
(b) Kaplan-Meier median rise time by period of the peak, with 95% intervals. Horizontal bars: the periods.
Reads the plotted values of the life-cycle measurement (Supplemental Material, Sec. S15) from a JSON file.
The figure is drawn at the width of one journal column, so the font sizes below are the printed sizes.
Reads figure_data/fig4_lifecycle.json and writes outputs/fig4_lifecycle.png.
Run: python figure_code/plot_fig4_lifecycle.py"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "figure_data", "fig4_lifecycle.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "outputs", "fig4_lifecycle.png")
d = json.load(open(SRC)); lr = np.array(d["log2_ratio_concepts"]); co = d["cohorts"]
TICK, LAB, LET = 6.1, 6.6, 9.7                    # tick labels, axis labels, panel letters (points), as in Fig. 1
LETTER_FONT = "DejaVu Sans"                       # panel letters in an Arial-metric font when one is installed
for name in ("Arimo", "Arial", "Liberation Sans"):
    try: font_manager.findfont(name, fallback_to_default=False); LETTER_FONT = name; break
    except Exception: pass
fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.62), dpi=100)
fig.subplots_adjust(left=0.118, right=0.992, bottom=0.222, top=0.885, wspace=0.40)
n, _, _ = a.hist(lr, bins=np.linspace(-3, 3, 31), color="C0", alpha=.7); a.axvline(0, color="k", lw=.5, zorder=0)
med = np.log2(d["decline_over_rise"]); a.axvline(med, color="k", lw=.8, ls="--")                       # the median ratio
a.set_xticks(range(-3, 4)); a.set_xticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"])               # logarithmic axis, labeled with the ratios
a.set_ylim(0, 1.40 * n.max())
a.text(med + 0.18, 0.955, "median\n%.2f" % d["decline_over_rise"], transform=a.get_xaxis_transform(), fontsize=TICK, ha="left", va="top", linespacing=1.1)
a.set_xlabel("Decline time / rise time", fontsize=LAB, labelpad=2); a.set_ylabel("Number of concepts", fontsize=LAB, labelpad=2)
first = np.array([int(r["cohort"][:4]) for r in co]); last = np.array([int(r["cohort"][5:]) for r in co]); mid = (first + last) / 2
y = np.array([r["km_rise"] for r in co]); lo = np.array([r["lo"] for r in co]); hi = np.array([r["hi"] for r in co])
b.errorbar(mid, y, yerr=[y - lo, hi - y], xerr=(last - first) / 2, fmt="o", ms=3, color="C0", capsize=1.5, lw=0.8, capthick=0.8)
b.set_xlim(1920, 2010); b.set_xticks([1925, 1950, 1975, 2000]); b.set_ylim(0, 10)
b.set_xlabel("Year of the peak", fontsize=LAB, labelpad=2); b.set_ylabel("Median rise time (years)", fontsize=LAB, labelpad=2)
for ax, s in ((a, "(a)"), (b, "(b)")):
    ax.tick_params(labelsize=TICK, length=2.5, width=0.6, pad=2)
    for sp in ax.spines.values(): sp.set_linewidth(0.65)
    p = ax.get_position(); fig.text(p.x0 - 0.112, 0.995, s, fontsize=LET, family=LETTER_FONT, ha="left", va="top")   # top left, outside the frame
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True); fig.savefig(OUT, dpi=600)
print("wrote", os.path.basename(OUT), "; decline/rise", round(d["decline_over_rise"], 2), [round(d["ratio_lo"], 2), round(d["ratio_hi"], 2)], "n", d["n_completed"], "letters in", LETTER_FONT)
