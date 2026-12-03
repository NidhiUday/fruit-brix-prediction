"""Step 4: figures for the report (run last; reads the outputs of steps 1-3).

  figures/fig1_spectra.pdf    representative raw and white-referenced spectra:
                              for each main variety, the files at the 10th,
                              50th and 90th percentile of Brix
  figures/fig2_qc_and_pls.pdf (a) total intensity per file by collection date,
                              showing the QC flags; (b) PLS held-out
                              predictions vs measured Brix

Run:  python src/04_figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from brix_common import (ABSW_COLS, FIG_DIR, INK_2, OUT_DIR, RAW_COLS, VARIETY_COLORS,
                         VARIETY_ORDER, WAVELENGTHS, set_plot_style)

MAIN_VARIETIES = {"Guava": ["Red guava", "White guava"], "Mango": ["Neelam", "Totapuri"]}
LEVELS = [(0.10, ":", "10th pct. Brix"), (0.50, "-", "median Brix"), (0.90, "--", "90th pct. Brix")]
FLAG_STYLE = {  # QC flag -> (label, colour, marker)
    "": ("Passes QC", "#9c9c9c", "o"),
    "below_dark": ("Below dark level", "#191919", "v"),
    "brighter_than_white_visible": ("Brighter than white", "#ec4647", "^"),
    "no_white_ref": ("No earlier white", "#6a4ce2", "s"),
}


def load_table() -> pd.DataFrame:
    t = pd.read_csv(OUT_DIR / "sample_table.csv")
    t["scan_time"] = pd.to_datetime(t["scan_time"], utc=True).dt.tz_convert("Asia/Kolkata")
    t["qc_flags"] = t["qc_flags"].fillna("").str.replace(";short_file", "").str.replace("short_file", "")
    return t


def representative_files(g: pd.DataFrame) -> list:
    """Rows at the 10th, 50th and 90th percentile of Brix (nearest file)."""
    g = g.sort_values(["brix", "source_file"]).reset_index(drop=True)
    return [g.iloc[int(round(q * (len(g) - 1)))] for q, _, _ in LEVELS]


def fig_spectra(t: pd.DataFrame) -> None:
    ok = t[t["spectral_qc_pass"]]
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 2.6), sharex=True)
    for row, (fruit, varieties) in enumerate(MAIN_VARIETIES.items()):
        for col, (cols, ylabel) in enumerate([(RAW_COLS, "Raw intensity"),
                                              (ABSW_COLS, r"Absorbance $A^{(W)}$")]):
            ax = axes[row, col]
            for v in varieties:
                for (q, ls, _), r in zip(LEVELS, representative_files(ok[ok["variety_label"] == v])):
                    ax.plot(WAVELENGTHS, r[cols].to_numpy(float), color=VARIETY_COLORS[v], ls=ls, lw=1.2)
            if col == 1:
                ax.axhline(0, color=INK_2, lw=0.6)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{fruit}: {'raw' if col == 0 else 'white-referenced'}", loc="left")
            if row == 1:
                ax.set_xlabel("Wavelength (nm)")
        handles = [Line2D([], [], color=VARIETY_COLORS[v], lw=2) for v in varieties]
        axes[row, 1].legend(handles, varieties, loc="upper left", bbox_to_anchor=(1.0, 1.02))
    style = [Line2D([], [], color=INK_2, ls=ls, lw=1.2) for _, ls, _ in LEVELS]
    fig.legend(style, [lab for _, _, lab in LEVELS], loc="lower left", bbox_to_anchor=(0.79, 0.08),
               fontsize=6.5, handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 1))
    fig.savefig(FIG_DIR / "fig1_spectra.pdf")
    fig.savefig(FIG_DIR / "fig1_spectra.png", dpi=200)
    plt.close(fig)


def fig_qc_and_pls(t: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.2), gridspec_kw={"width_ratios": [1.3, 1]})

    # (a) Total raw intensity per file by date; device 1 left of the tick, device 2 right.
    t = t.assign(date=t["scan_time"].dt.normalize(), total=t[RAW_COLS].sum(axis=1))
    dates = sorted(t["date"].unique())
    pos = {d: i for i, d in enumerate(dates)}
    for flag, (label, color, marker) in FLAG_STYLE.items():
        g = t[t["qc_flags"] == flag]
        if g.empty:
            continue
        x = (g["date"].map(pos).to_numpy() + np.where(g["device_id"] == 1, -0.2, 0.2)
             + rng.uniform(-0.12, 0.12, len(g)))
        ax1.scatter(x, g["total"], s=9 if flag else 5, color=color, marker=marker, lw=0,
                    alpha=0.9 if flag else 0.5, label=f"{label} ({len(g)})")
    ax1.set_yscale("log")
    ax1.set_xticks(range(len(dates)), [pd.Timestamp(d).strftime("%d %b") for d in dates],
                   rotation=55, ha="right", rotation_mode="anchor", fontsize=6)
    ax1.set_ylabel("Sum of 18 raw intensities")
    ax1.set_title("(a) Intensity per file by date", loc="left")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="lower left", fontsize=5.8, handletextpad=0.2, borderaxespad=0.2)

    # (b) PLS (absW) held-out predictions vs measured Brix, coloured by variety.
    p = pd.read_csv(OUT_DIR / "pls_predictions.csv")
    p = p[p["features"] == "absW"]
    for v in [v for v in VARIETY_ORDER if v in set(p["variety_label"])]:
        g = p[p["variety_label"] == v]
        ax2.scatter(g["brix"], g["pred"], s=5, color=VARIETY_COLORS[v], alpha=0.7, lw=0, label=v)
    lim = (4, 32)
    ax2.plot(lim, lim, color=INK_2, lw=0.8)
    ax2.set_xlim(lim)
    ax2.set_ylim(lim)
    ax2.set_aspect("equal")
    ax2.set_xlabel("Measured Brix (°Bx)")
    ax2.set_ylabel("Predicted Brix (°Bx)")
    ax2.set_title(r"(b) PLS on $A^{(W)}$, held-out", loc="left")
    ax2.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6, handletextpad=0.1, markerscale=1.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_qc_and_pls.pdf")
    fig.savefig(FIG_DIR / "fig2_qc_and_pls.png", dpi=200)
    plt.close(fig)


def main() -> None:
    set_plot_style()
    FIG_DIR.mkdir(exist_ok=True)
    t = load_table()
    fig_spectra(t)
    fig_qc_and_pls(t)
    print(f"Figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
