"""Step 6 (week 2): summary table and figures for the model comparison.

Reads the outputs of steps 2 and 5 and writes
  outputs/week2_summary.csv      report table: baselines and every family per
                                 setting, pooled and within main variety
                                 (harmonised varieties, same 406 QC-pass files)
  figures/fig3_delta_rmse.pdf    RMSE difference from the variety-mean baseline
                                 per main variety, with 95% fruit-cluster
                                 bootstrap intervals
  figures/fig4_diagnostics.pdf   (a) within-variety signal of the Selected
                                 model; (b) its residuals by collection date
                                 and device

Run:  python src/06_week2_figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from brix_common import FIG_DIR, INK, INK_2, OUT_DIR, VARIETY_COLORS, regression_metrics, set_plot_style

MAIN_VARIETIES = {"Guava": ["Red guava", "White guava"], "Mango": ["Neelam", "Totapuri"]}
MAIN = [v for vs in MAIN_VARIETIES.values() for v in vs]
SETTINGS = {"spectra": "Spectra only", "spectra+variety": "Spectra + variety",
            "within-variety": "Within-variety models"}
FAMILIES = ["PLS", "PCR", "Ridge", "Kernel ridge", "SVR", "Random forest", "Gradient boosting", "Selected"]


def load():
    p = pd.read_csv(OUT_DIR / "week2_predictions.csv")
    b = pd.read_csv(OUT_DIR / "baseline_predictions.csv")
    b = b[b["subset"] == "spectral_qc_pass"]
    boot = pd.read_csv(OUT_DIR / "week2_bootstrap.csv")
    return p, b, boot


def summary_row(name: str, setting: str, g: pd.DataFrame, col: str) -> dict:
    row = {"setting": setting, "model": name}
    for fruit in ["Guava", "Mango"]:
        gf = g[g["fruit"] == fruit]
        m = regression_metrics(gf["brix"], gf[col])
        row.update({f"{fruit}_rmse": m["rmse"], f"{fruit}_mae": m["mae"], f"{fruit}_r2": m["r2"]})
    for v in MAIN:
        gv = g[g["variety"] == v]
        m = regression_metrics(gv["brix"], gv[col])
        row.update({f"rmse_{v}": m["rmse"], f"r2_{v}": m["r2"],
                    f"r_{v}": np.corrcoef(gv["brix"], gv[col])[0, 1] if gv[col].std() > 0 else np.nan})
    return row


def summary_table(p: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    rows = [summary_row("Fruit mean", "baseline", b, "pred_fruit_mean"),
            summary_row("Variety mean", "baseline", b, "pred_variety_mean")]
    for setting in SETTINGS:
        for fam in FAMILIES:
            g = p[(p["setting"] == setting) & (p["family"] == fam)]
            assert len(g) == len(b) and set(g["source_file"]) == set(b["source_file"])
            rows.append(summary_row(fam, setting, g, "pred"))
    return pd.DataFrame(rows)


def fig_delta(boot: pd.DataFrame) -> None:
    """Forest plot: one panel per setting, one row per family, one mark per main
    variety (in the variety colours used throughout the reports)."""
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.35), sharey=True, sharex=True)
    offsets = dict(zip(MAIN, np.linspace(0.27, -0.27, len(MAIN))))  # legend order, top to bottom
    ypos = {f: i for i, f in enumerate(reversed(FAMILIES))}
    for ax, (setting, title) in zip(axes, SETTINGS.items()):
        d = boot[(boot["setting"] == setting) & boot["level"].isin(MAIN)]
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.axhspan(ypos["Selected"] - 0.5, ypos["Selected"] + 0.5, color="#f3f3f3", lw=0, zorder=0)
        for v in MAIN:
            dv = d[d["level"] == v].set_index("family").loc[FAMILIES]
            y = np.array([ypos[f] for f in FAMILIES]) + offsets[v]
            ax.errorbar(dv["delta_rmse"], y, xerr=[dv["delta_rmse"] - dv["ci_low"], dv["ci_high"] - dv["delta_rmse"]],
                        fmt="o", ms=3, color=VARIETY_COLORS[v], elinewidth=0.9, capsize=0, label=v)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(ypos.values()), list(ypos.keys()))
    axes[0].tick_params(axis="y", length=0)
    handles = [Line2D([], [], color=VARIETY_COLORS[v], marker="o", ms=3.5, lw=0.9) for v in MAIN]
    fig.supxlabel(r"RMSE of model $-$ RMSE of variety-mean baseline (°Bx); below 0 = better than the baseline",
                  fontsize=7.5, color=INK_2, x=0.55, y=0.09)
    fig.legend(handles, MAIN, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.02), handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG_DIR / "fig3_delta_rmse.pdf")
    fig.savefig(FIG_DIR / "fig3_delta_rmse.png", dpi=200)
    plt.close(fig)


def fig_diagnostics(p: pd.DataFrame, b: pd.DataFrame, setting: str) -> None:
    """(a) Brix and prediction, both relative to the variety-mean baseline, for
    the main varieties: a model with within-variety signal follows the diagonal.
    (b) Residuals of the same model by collection date and device."""
    g = p[(p["setting"] == setting) & (p["family"] == "Selected")]
    g = g.merge(b[["source_file", "pred_variety_mean"]], on="source_file", validate="one_to_one")
    g["scan_time"] = pd.to_datetime(g["scan_time"], utc=True).dt.tz_convert("Asia/Kolkata")
    g["resid"] = g["pred"] - g["brix"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.15), gridspec_kw={"width_ratios": [1, 1.35]})
    lim = (-8, 8)
    ax1.plot(lim, lim, color=INK_2, lw=0.8)
    ax1.axhline(0, color="#c2c2c2", lw=0.6)
    for v in MAIN:
        gv = g[g["variety"] == v]
        ax1.scatter(gv["brix"] - gv["pred_variety_mean"], gv["pred"] - gv["pred_variety_mean"], s=6,
                    color=VARIETY_COLORS[v], alpha=0.75, lw=0, label=v)
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Measured $-$ variety mean (°Bx)")
    ax1.set_ylabel("Predicted $-$ variety mean (°Bx)")
    ax1.set_title("(a) Within-variety signal", loc="left")
    ax1.legend(loc="upper left", fontsize=6, handletextpad=0.1, markerscale=1.5, borderaxespad=0.1)

    # (b) residual by date; device 1 left of the tick, device 2 right
    rng = np.random.default_rng(0)
    g["date"] = g["scan_time"].dt.normalize()
    dates = sorted(g["date"].unique())
    pos = {d: i for i, d in enumerate(dates)}
    ax2.axhline(0, color=INK_2, lw=0.8)
    g = g[g["variety"].isin(MAIN)]
    for v in MAIN:
        gv = g[g["variety"] == v]
        x = (gv["date"].map(pos).to_numpy() + np.where(gv["device_id"] == 1, -0.2, 0.2)
             + rng.uniform(-0.1, 0.1, len(gv)))
        ax2.scatter(x, gv["resid"], s=5, color=VARIETY_COLORS[v], alpha=0.75, lw=0)
    grp = g.groupby(["date", "device_id"])["resid"]
    med = grp.median()[grp.size() >= 3]  # no median bar for a single file
    for (d, dev), m in med.items():
        x = pos[d] + (-0.2 if dev == 1 else 0.2)
        ax2.plot([x - 0.15, x + 0.15], [m, m], color=INK, lw=1.2)
    for f, text, dx, dy in [("White_guava__fruit_0080__subsample_01", "spectral outlier", 0.35, 0.0),
                            ("White_guava__fruit_0006__subsample_01", "only file left from\nflagged 10 Sep session", -0.3, -3.0)]:
        r = g[g["source_file"].str.contains(f)].iloc[0]
        x = pos[r["date"]] + (-0.2 if r["device_id"] == 1 else 0.2)
        ax2.annotate(text, (x, r["resid"]), xytext=(x + dx, r["resid"] + dy), fontsize=5.5, color=INK_2,
                     ha="left" if dx > 0 else "right", va="center",
                     arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.5))
    ax2.set_xticks(range(len(dates)), [pd.Timestamp(d).strftime("%d %b") for d in dates],
                   rotation=55, ha="right", rotation_mode="anchor", fontsize=6)
    ax2.grid(axis="x", visible=False)
    ax2.set_ylabel("Residual (°Bx)")
    ax2.set_title("(b) Residual by date and device", loc="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_diagnostics.pdf")
    fig.savefig(FIG_DIR / "fig4_diagnostics.png", dpi=200)
    plt.close(fig)


def main() -> None:
    set_plot_style()
    FIG_DIR.mkdir(exist_ok=True)
    p, b, boot = load()
    s = summary_table(p, b)
    s.to_csv(OUT_DIR / "week2_summary.csv", index=False, float_format="%.4f")
    fig_delta(boot)
    # Diagnostics are shown for the spectra+variety setting, fixed in advance
    # (the variety is known when a fruit is scanned), not chosen by test score.
    fig_diagnostics(p, b, "spectra+variety")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        cols = ["setting", "model", "Guava_rmse", "Guava_r2", "Mango_rmse", "Mango_r2",
                *[f"rmse_{v}" for v in MAIN], *[f"r_{v}" for v in MAIN]]
        print(s[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
