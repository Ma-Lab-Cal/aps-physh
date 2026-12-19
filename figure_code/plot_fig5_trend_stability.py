"""Fig. 5 of the paper: trend stability.
Discipline shares of seven disciplines (model labels through 2016, author labels from 2017, equal
fractional weights, three-year centered rolling mean). Band: two standard deviations of the
run-to-run spread, from the second labeling of a tenth of the papers. Dashed and dotted: the same
shares from the fine-tuned SciBERT and the TF-IDF classifier on the model-labeled papers.
Reads figure_data/trend_bands.npz. Also prints the band widths and classifier gaps by era.
Run: python figure_code/plot_fig5_trend_stability.py"""
import colorsys, json, os, numpy as np, matplotlib
HERE = os.path.dirname(os.path.abspath(__file__)); OUTDIR = os.path.join(HERE, "..", "outputs")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
z = np.load(os.path.join(HERE, "..", "figure_data", "trend_bands.npz"), allow_pickle=True); Y = z["years"]; D = list(z["disciplines"]); DI = {d: i for i, d in enumerate(D)}
raw = np.where((Y <= 2016)[:, None], z["raw_model_disc"], z["raw_authors_disc"])          # the map, year by year
roll = np.vstack([np.nanmean(raw[max(0, i - 1):i + 2], axis=0) for i in range(len(Y))])   # three-year centered mean across the join
sd = np.where((Y <= 2016)[:, None], z["model_disc_sd"], 0.0)
def fig4_color(i):
    r, g, b, _ = plt.get_cmap("tab20")(i); h, l, s_ = colorsys.rgb_to_hls(r, g, b); return colorsys.hls_to_rgb(h, l * 1.1, s_ * 0.9)
SHOW = [("Condensed Matter, Materials & Applied Physics", "Condensed Matter", 0), ("Atomic, Molecular & Optical", "Atomic", 1), ("Nuclear Physics", "Nuclear Physics", 3),
        ("Particles & Fields", "Particles & Fields", 2), ("Statistical Physics & Thermodynamics", "Statistical Physics", 4), ("Gravitation, Cosmology & Astrophysics", "Gravitation", 5),
        ("Plasma Physics", "Plasma Physics", 9)]
m16 = Y <= 2016
fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=100); handles, labels = [], []
for d, lab, ci in SHOW:
    i = DI[d]; col = fig4_color(ci)
    ax.fill_between(Y, roll[:, i] - 2 * sd[:, i], roll[:, i] + 2 * sd[:, i], color=col, alpha=0.35, linewidth=0)
    ax.plot(Y, roll[:, i], color=col, lw=1.0)
    ax.plot(Y[m16], z["cls_b2_scibert"][m16, i], color=col, lw=1.5, ls="--", alpha=0.9); ax.plot(Y[m16], z["cls_b1_tfidf"][m16, i], color=col, lw=1.1, ls=":", alpha=0.75)
    handles.append(Line2D([], [], color=col, lw=2.2)); labels.append(lab)
handles += [Line2D([], [], color="k", lw=1.5, ls="--"), Line2D([], [], color="k", lw=1.1, ls=":")]; labels += ["SciBERT", "TF-IDF classifier"]
ax.set_xlim(Y.min(), Y.max()); ax.set_ylim(0, 62); ax.set_xlabel("Year", fontsize=16); ax.set_ylabel("Share of papers (%)", fontsize=16); ax.tick_params(labelsize=14)
ax.legend(handles, labels, fontsize=9, ncol=3, frameon=False, loc="upper right", handlelength=1.3, columnspacing=0.9, labelspacing=0.3, borderaxespad=0.2)
fig.tight_layout(); os.makedirs(OUTDIR, exist_ok=True); fig.savefig(os.path.join(OUTDIR, "fig5_trend_stability.png"), dpi=200); print("wrote outputs/fig5_trend_stability.png")
# numbers for the text: band width by era, classifier gaps by era (model years)
era = {"1893-1919": (Y <= 1919), "1920-1945": (Y >= 1920) & (Y <= 1945), "1946-1969": (Y >= 1946) & (Y <= 1969), "1970-2016": (Y >= 1970) & (Y <= 2016)}
idx = [DI[d] for d, _, _ in SHOW]; out = {}
for k, m in era.items():
    out[k] = dict(two_sd_mean_all17=float(np.nanmean(2 * z["model_disc_sd"][m])), two_sd_mean_seven=float(np.nanmean(2 * z["model_disc_sd"][m][:, idx])), two_sd_max_seven=float(np.nanmax(2 * z["model_disc_sd"][m][:, idx])),
                  gap_scibert_seven=float(np.nanmean(np.abs(z["cls_b2_scibert"][m][:, idx] - z["model_disc"][m][:, idx]))), gap_tfidf_seven=float(np.nanmean(np.abs(z["cls_b1_tfidf"][m][:, idx] - z["model_disc"][m][:, idx]))))
mm = (Y >= 1950) & (Y <= 2016)
for name in ("cls_b2_scibert", "cls_b1_tfidf"):
    a, b = z[name][mm][:, idx], z["model_disc"][mm][:, idx]; out[f"corr_1950_2016_{name}"] = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    out[f"corr_by_disc_1950_2016_{name}"] = {SHOW[j][1]: float(np.corrcoef(a[:, j], b[:, j])[0, 1]) for j in range(len(idx))}
out["two_sd_mean_all_cells_1893_2016"] = float(np.nanmean(2 * z["model_disc_sd"][m16]))
json.dump(out, open(os.path.join(OUTDIR, "fig5_trend_stability_numbers.json"), "w"), indent=1); print(json.dumps(out, indent=1)[:1800])
