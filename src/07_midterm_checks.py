"""Step 7 (mid-term): fast robustness checks and where the signal is.

All checks use the 406 QC-pass files and fruit-grouped validation. To run
in seconds, the model here is ridge regression on standardised absW (alpha
chosen by inner GroupKFold on training fruits), not the full week-2 search.

  1. Noise floor: Brix spread between the sides of one fruit, the error left
     even if a model knew each fruit's mean Brix exactly.
  2. Wavelength signal: correlation between absW and Brix within each main
     variety, with 95% fruit-cluster bootstrap intervals.
  3. Repeated splits: five new outer fold assignments (seeds 1-5); ridge with
     variety indicators and per-variety ridge vs. the variety-mean baseline.
  4. Leave one collection date out within each main variety.

Outputs: outputs/midterm_noise_floor.csv, midterm_wavelength_corr.csv,
midterm_repeated_splits.csv, midterm_lodo.csv, figures/fig5_signal.pdf
Run:  python src/07_midterm_checks.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from brix_common import ABSW_COLS, FIG_DIR, INK_2, OUT_DIR, VARIETY_COLORS, WAVELENGTHS, set_plot_style

MAIN = {"Guava": ["Red guava", "White guava"], "Mango": ["Neelam", "Totapuri"]}
ALL_MAIN = [v for vs in MAIN.values() for v in vs]
SEED = 2026
rng = np.random.default_rng(SEED)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def ridge_fit_predict(train, test, add_variety=False, varieties=()):
    def X(d):
        S = d[ABSW_COLS].to_numpy(float)
        if add_variety:
            S = np.column_stack([S, *[(d["variety"] == v).to_numpy(float) for v in varieties]])
        return S
    n_groups = train["fruit_uid"].nunique()
    inner = GroupKFold(n_splits=min(5, n_groups), shuffle=True, random_state=SEED)
    search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": np.logspace(-3, 3, 13)},
                          cv=inner, scoring="neg_root_mean_squared_error")
    search.fit(X(train), train["brix"].to_numpy(), groups=train["fruit_uid"].to_numpy())
    return search.predict(X(test))


def noise_floor(t):
    rows = []
    for v in ALL_MAIN:
        d = t[t["variety"] == v]
        g = d.groupby("fruit_uid")["brix"]
        multi = g.size() >= 2
        dev = d["brix"] - g.transform("mean")
        k = d["fruit_uid"].map(multi)
        # pooled within-fruit SD (degrees of freedom: files - fruits)
        n_files, n_fruits = int(k.sum()), int(multi.sum())
        within_sd = np.sqrt((dev[k] ** 2).sum() / (n_files - n_fruits))
        rows.append({"variety": v, "fruits": d["fruit_uid"].nunique(), "files": len(d),
                     "total_sd": d["brix"].std(ddof=1), "within_fruit_sd": within_sd,
                     "between_fruit_sd": g.mean().std(ddof=1)})
    return pd.DataFrame(rows)


def wavelength_corr(t, n_boot=1000):
    rows = []
    for v in ALL_MAIN:
        d = t[t["variety"] == v].reset_index(drop=True)
        codes, uniq = pd.factorize(d["fruit_uid"])
        idx = [np.flatnonzero(codes == i) for i in range(len(uniq))]
        draws = [np.concatenate([idx[j] for j in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n_boot)]
        for c, wl in zip(ABSW_COLS, WAVELENGTHS):
            x, y = d[c].to_numpy(float), d["brix"].to_numpy(float)
            r = np.corrcoef(x, y)[0, 1]
            boot = [np.corrcoef(x[b], y[b])[0, 1] for b in draws]
            rows.append({"variety": v, "wavelength_nm": wl, "r": r,
                         "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)})
    return pd.DataFrame(rows)


def repeated_splits(t, seeds=(1, 2, 3, 4, 5)):
    rows = []
    for seed in seeds:
        for fruit, mains in MAIN.items():
            d = t[t["fruit"] == fruit]
            fr = d.groupby("fruit_uid")["variety"].first()
            strat = fr.where(fr.isin(mains), "small")
            folds = dict(zip(fr.index, np.zeros(len(fr), int)))
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for k, (_, te) in enumerate(sgkf.split(fr.index, strat, groups=fr.index), start=1):
                for f in fr.index[te]:
                    folds[f] = k
            d = d.assign(fold=d["fruit_uid"].map(folds))
            varieties = tuple(sorted(d["variety"].unique()))
            pred = {"variety_mean": pd.Series(np.nan, d.index), "ridge+variety": pd.Series(np.nan, d.index),
                    "ridge within-variety": pd.Series(np.nan, d.index)}
            for k in range(1, 6):
                tr, te = d[d["fold"] != k], d[d["fold"] == k]
                means = tr.groupby("variety")["brix"].mean()
                vm = te["variety"].map(means).fillna(tr["brix"].mean())
                pred["variety_mean"][te.index] = vm
                pred["ridge+variety"][te.index] = ridge_fit_predict(tr, te, True, varieties)
                wv = vm.copy()  # small groups keep the variety-mean prediction
                for v in mains:
                    trv, tev = tr[tr["variety"] == v], te[te["variety"] == v]
                    if len(tev):
                        wv[tev.index] = ridge_fit_predict(trv, tev)
                pred["ridge within-variety"][te.index] = wv
            base = rmse(d["brix"], pred["variety_mean"])
            for m in ["ridge+variety", "ridge within-variety"]:
                rows.append({"seed": seed, "fruit": fruit, "model": m, "rmse": rmse(d["brix"], pred[m]),
                             "rmse_variety_mean": base, "delta_rmse": rmse(d["brix"], pred[m]) - base})
    return pd.DataFrame(rows)


def leave_one_date_out(t):
    t = t.assign(date=pd.to_datetime(t["scan_time"], utc=True).dt.tz_convert("Asia/Kolkata").dt.strftime("%d %b"))
    rows = []
    for v in ALL_MAIN:
        d = t[t["variety"] == v]
        pv, pr = pd.Series(np.nan, d.index), pd.Series(np.nan, d.index)
        for date in sorted(d["date"].unique()):
            tr, te = d[d["date"] != date], d[d["date"] == date]
            pv[te.index] = tr["brix"].mean()
            pr[te.index] = ridge_fit_predict(tr, te)
        rows.append({"variety": v, "dates": d["date"].nunique(), "files": len(d),
                     "rmse_variety_mean": rmse(d["brix"], pv), "rmse_ridge": rmse(d["brix"], pr),
                     "delta_rmse": rmse(d["brix"], pr) - rmse(d["brix"], pv)})
    return pd.DataFrame(rows)


def fig_signal(wc: pd.DataFrame, nf: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax1.axhline(0, color=INK_2, lw=0.8)
    for v in ALL_MAIN:
        g = wc[wc["variety"] == v]
        ax1.fill_between(g["wavelength_nm"], g["ci_low"], g["ci_high"], color=VARIETY_COLORS[v], alpha=0.12, lw=0)
        ax1.plot(g["wavelength_nm"], g["r"], color=VARIETY_COLORS[v], lw=1.4, marker="o", ms=2.5, label=v)
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel(r"$r$($A^{(W)}$, Brix) within variety")
    ax1.set_title("(a) Wavelength signal within variety", loc="left")
    ax1.legend(loc="lower left", fontsize=6, ncol=2, handlelength=1.5)
    y = np.arange(len(nf))
    ax2.barh(y + 0.18, nf["total_sd"], height=0.34, color="#c2c2c2", label="Within variety")
    ax2.barh(y - 0.18, nf["within_fruit_sd"], height=0.34, color=[VARIETY_COLORS[v] for v in nf["variety"]],
             label="Within fruit")
    ax2.set_yticks(y, nf["variety"])
    ax2.invert_yaxis()
    ax2.set_xlabel("°Bx")
    ax2.set_title("(b) Noise floor", loc="left")
    ax2.grid(axis="y", visible=False)
    ax2.set_xlim(0, 4.4)  # room for the legend beside the short guava bars
    ax2.legend(loc="upper right", fontsize=5.5, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_signal.pdf")
    fig.savefig(FIG_DIR / "fig5_signal.png", dpi=200)
    plt.close(fig)


def main() -> None:
    set_plot_style()
    t = pd.read_csv(OUT_DIR / "sample_table.csv")
    t = t[t["spectral_qc_pass"]].reset_index(drop=True)
    nf = noise_floor(t)
    wc = wavelength_corr(t)
    rs = repeated_splits(t)
    lo = leave_one_date_out(t)
    for name, df in [("noise_floor", nf), ("wavelength_corr", wc), ("repeated_splits", rs), ("lodo", lo)]:
        df.to_csv(OUT_DIR / f"midterm_{name}.csv", index=False, float_format="%.4f")
    fig_signal(wc, nf)
    pd.set_option("display.width", 200)
    print(nf.round(2).to_string(index=False))
    print(wc.assign(sig=(wc.ci_low > 0) | (wc.ci_high < 0)).round(2).pivot(index="wavelength_nm", columns="variety", values="r").to_string())
    print(wc[(wc.ci_low > 0) | (wc.ci_high < 0)].round(2).to_string(index=False))
    print(rs.round(2).to_string(index=False))
    print(rs.groupby(["fruit", "model"])["delta_rmse"].agg(["mean", "min", "max"]).round(2))
    print(lo.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
