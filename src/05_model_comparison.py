"""Step 5 (week 2): compare model families under nested, fruit-grouped CV.

Three settings, reported separately:
  spectra          one model per fruit type, spectral features only
  spectra+variety  one model per fruit type, spectra plus one-hot variety
  within-variety   one model per main variety (Red guava, White guava,
                   Neelam, Totapuri), spectral features only; Thai guava has
                   too few fruits and is predicted by its training mean

For every setting, fruit type / variety and outer fold (the saved folds in
outputs/folds.csv, the same held-out fruits as all earlier models):
  * each model family's hyperparameters, feature set (raw, log raw, absW,
    absDW without 410 nm) and preprocessing (none or SNV) are chosen by a
    5-fold GroupKFold on the TRAINING fruits only;
  * "Selected" picks, again from inner-CV scores only, the family with the
    lowest inner RMSE, so its outer score is an honest estimate for the whole
    search (~800 candidate configurations per setting).
Outer test scores are never used to choose anything.

Outputs (in outputs/):
  week2_predictions.csv  held-out predictions for every family + Selected
  week2_selection.csv    per outer fold: chosen family, settings, inner RMSE
  week2_metrics.csv      pooled and within-variety RMSE / MAE / R2
  week2_bootstrap.csv    RMSE difference vs the variety-mean baseline with
                         95% fruit-cluster bootstrap intervals

Run after steps 1-3:  python src/05_model_comparison.py   (~10 min on 10 cores)
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from brix_common import ABSDW_COLS, ABSW_COLS, OUT_DIR, RAW_COLS, regression_metrics

SEED = 2026
N_BOOT = 2000
MAIN_VARIETIES = {"Guava": ["Red guava", "White guava"], "Mango": ["Neelam", "Totapuri"]}
FEATURE_SETS = {
    "raw": RAW_COLS,
    "lograw": RAW_COLS,                                   # log10 applied in transform
    "absW": ABSW_COLS,
    "absDW": [c for c in ABSDW_COLS if c != "absDW_410"],  # 410 nm mostly invalid (week 1)
}


class SpectralFeatures(BaseEstimator, TransformerMixin):
    """Select a feature set, fill the few missing values with TRAINING medians,
    optionally apply SNV (centre and scale each spectrum on its own), and
    optionally append one-hot variety indicators."""

    def __init__(self, feature_set="absW", snv=False, add_variety=False, varieties=()):
        self.feature_set = feature_set
        self.snv = snv
        self.add_variety = add_variety
        self.varieties = varieties

    def _spectra(self, X):
        S = X[FEATURE_SETS[self.feature_set]].to_numpy(float)
        return np.log10(S) if self.feature_set == "lograw" else S

    def fit(self, X, y=None):
        self.medians_ = np.nanmedian(self._spectra(X), axis=0)
        return self

    def transform(self, X):
        S = self._spectra(X)
        S = np.where(np.isnan(S), self.medians_, S)
        if self.snv:
            S = (S - S.mean(axis=1, keepdims=True)) / S.std(axis=1, keepdims=True)
        if self.add_variety:
            onehot = [(X["variety"].to_numpy() == v).astype(float) for v in self.varieties]
            S = np.column_stack([S, *onehot])
        return S


# Model families and their hyperparameter grids. Every family is also searched
# over the 4 feature sets x 2 preprocessing options (8 combinations).
FAMILIES = {
    "PLS": (PLSRegression(scale=False),
            {"model__n_components": list(range(1, 16))}),
    "PCR": (Pipeline([("pca", PCA()), ("lr", LinearRegression())]),
            {"model__pca__n_components": list(range(1, 18))}),
    "Ridge": (Ridge(),
              {"model__alpha": list(np.logspace(-3, 3, 13))}),
    "Kernel ridge": (KernelRidge(kernel="rbf"),
                     {"model__alpha": [1e-3, 1e-2, 1e-1, 1.0],
                      "model__gamma": [0.003, 0.01, 0.03, 0.1, 0.3]}),
    "SVR": (SVR(kernel="rbf"),
            {"model__C": [1, 10, 100], "model__epsilon": [0.1, 0.5],
             "model__gamma": ["scale", 0.01, 0.1]}),
    "Random forest": (RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1),
                      {"model__max_features": [0.33, 0.66, 1.0],
                       "model__min_samples_leaf": [1, 3, 5]}),
    "Gradient boosting": (GradientBoostingRegressor(n_estimators=300, subsample=0.8, random_state=SEED),
                          {"model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3],
                           "model__min_samples_leaf": [3, 10]}),
}
BASE_GRID = {"feat__feature_set": list(FEATURE_SETS), "feat__snv": [False, True]}
KEEP = ["source_file", "fruit", "variety", "variety_label", "fruit_uid", "device_id",
        "scan_time", "outer_fold", "brix"]


def n_configs() -> int:
    base = np.prod([len(v) for v in BASE_GRID.values()])
    return int(sum(base * np.prod([len(v) for v in g.values()]) for _, g in FAMILIES.values()))


def fit_unit(train: pd.DataFrame, test: pd.DataFrame, add_variety: bool, varieties: tuple):
    """Fit every family on one outer training split; return test predictions
    and inner-CV results. The inner splits are identical for all families."""
    inner = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    out = {}
    for fam, (est, grid) in FAMILIES.items():
        pipe = Pipeline([("feat", SpectralFeatures()), ("scale", StandardScaler()), ("model", clone(est))])
        g = {**BASE_GRID, **grid}
        if add_variety:
            g.update({"feat__add_variety": [True], "feat__varieties": [varieties]})
        search = GridSearchCV(pipe, g, cv=inner, scoring="neg_root_mean_squared_error",
                              n_jobs=-1, error_score="raise")
        search.fit(train, train["brix"].to_numpy(), groups=train["fruit_uid"].to_numpy())
        params = {k.split("__", 1)[1]: v for k, v in search.best_params_.items() if k != "feat__varieties"}
        out[fam] = (np.ravel(search.predict(test)), -search.best_score_, params)
    return out


def run(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds, selection = [], []
    units = []  # (setting, fruit, variety or None)
    for fruit in ["Guava", "Mango"]:
        units += [("spectra", fruit, None), ("spectra+variety", fruit, None)]
        units += [("within-variety", fruit, v) for v in MAIN_VARIETIES[fruit]]
    for setting, fruit, variety in units:
        d = t[(t["fruit"] == fruit) & ((t["variety"] == variety) if variety else True)]
        varieties = tuple(sorted(t.loc[t["fruit"] == fruit, "variety"].unique()))
        t0 = time.time()
        for k in sorted(d["outer_fold"].unique()):
            train, test = d[d["outer_fold"] != k], d[d["outer_fold"] == k]
            res = fit_unit(train, test, setting == "spectra+variety", varieties)
            chosen = min(res, key=lambda f: res[f][1])
            for fam, (pred, inner_rmse, params) in res.items():
                rows = test[KEEP].assign(setting=setting, family=fam, pred=pred,
                                         params=json.dumps(params, default=str))
                preds.append(rows)
                if fam == chosen:
                    preds.append(rows.assign(family="Selected"))
            selection.append({"setting": setting, "fruit": fruit, "variety": variety or "all",
                              "outer_fold": k, "chosen_family": chosen,
                              "inner_rmse": res[chosen][1], "params": json.dumps(res[chosen][2], default=str),
                              **{f"inner_rmse_{f}": res[f][1] for f in res}})
        print(f"{setting:16s} {fruit:5s} {variety or 'all':12s} done in {time.time() - t0:5.0f} s", flush=True)

    preds = pd.concat(preds, ignore_index=True)
    # Within-variety setting: small groups (Thai guava) get the training-split
    # mean of their variety (fruit mean if absent), so pooled guava scores
    # cover the same files as the other settings.
    small = t[(t["fruit"] == "Guava") & ~t["variety"].isin(MAIN_VARIETIES["Guava"])]
    fallback = []
    for k, test in small.groupby("outer_fold"):
        train = t[(t["fruit"] == "Guava") & (t["outer_fold"] != k)]
        means = train.groupby("variety")["brix"].mean()
        pred = test["variety"].map(means).fillna(train["brix"].mean()).to_numpy()
        for fam in [*FAMILIES, "Selected"]:
            fallback.append(test[KEEP].assign(setting="within-variety", family=fam, pred=pred,
                                              params="variety-mean fallback"))
    preds = pd.concat([preds, *fallback], ignore_index=True)
    return preds, pd.DataFrame(selection)


def metrics_table(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (setting, fam, fruit), g in preds.groupby(["setting", "family", "fruit"]):
        fold_rmse = [regression_metrics(f["brix"], f["pred"])["rmse"] for _, f in g.groupby("outer_fold")]
        row = {"setting": setting, "family": fam, "fruit": fruit, "n_files": len(g),
               **regression_metrics(g["brix"], g["pred"]),
               "fold_rmse_sd": np.std(fold_rmse, ddof=1)}
        for v in MAIN_VARIETIES[fruit]:
            m = regression_metrics(g.loc[g["variety"] == v, "brix"], g.loc[g["variety"] == v, "pred"])
            row[f"rmse_{v}"], row[f"r2_{v}"] = m["rmse"], m["r2"]
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_bootstrap(preds: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """RMSE(model) - RMSE(variety-mean baseline) on the same files, with a 95%
    interval from resampling whole fruits (all sides of a fruit together)."""
    rng = np.random.default_rng(SEED)
    base = base.set_index("source_file")["pred_variety_mean"]
    rows = []
    for (setting, fam, fruit), g in preds.groupby(["setting", "family", "fruit"]):
        for level in ["pooled", *MAIN_VARIETIES[fruit]]:
            gg = g if level == "pooled" else g[g["variety"] == level]
            err_m = (gg["pred"] - gg["brix"]).to_numpy() ** 2
            err_b = (base.loc[gg["source_file"]].to_numpy() - gg["brix"].to_numpy()) ** 2
            codes, uniq = pd.factorize(gg["fruit_uid"])
            sum_m = np.bincount(codes, err_m); sum_b = np.bincount(codes, err_b)
            cnt = np.bincount(codes)
            diff = np.sqrt(err_m.mean()) - np.sqrt(err_b.mean())
            draws = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
            n = cnt[draws].sum(axis=1)
            boot = np.sqrt(sum_m[draws].sum(axis=1) / n) - np.sqrt(sum_b[draws].sum(axis=1) / n)
            rows.append({"setting": setting, "family": fam, "fruit": fruit, "level": level,
                         "rmse_model": np.sqrt(err_m.mean()), "rmse_variety_mean": np.sqrt(err_b.mean()),
                         "delta_rmse": diff, "ci_low": np.percentile(boot, 2.5),
                         "ci_high": np.percentile(boot, 97.5)})
    return pd.DataFrame(rows)


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    t = pd.read_csv(OUT_DIR / "sample_table.csv")
    folds = pd.read_csv(OUT_DIR / "folds.csv")
    t = t[t["spectral_qc_pass"]].merge(folds[["fruit_uid", "outer_fold"]], on="fruit_uid",
                                       validate="many_to_one").reset_index(drop=True)
    print(f"{n_configs()} candidate configurations per setting; {len(t)} QC-pass files", flush=True)
    t0 = time.time()
    preds, selection = run(t)
    base = pd.read_csv(OUT_DIR / "baseline_predictions.csv")
    base = base[base["subset"] == "spectral_qc_pass"]

    preds.to_csv(OUT_DIR / "week2_predictions.csv", index=False, float_format="%.4f")
    selection.to_csv(OUT_DIR / "week2_selection.csv", index=False, float_format="%.4f")
    metrics = metrics_table(preds)
    metrics.to_csv(OUT_DIR / "week2_metrics.csv", index=False, float_format="%.4f")
    boot = cluster_bootstrap(preds, base)
    boot.to_csv(OUT_DIR / "week2_bootstrap.csv", index=False, float_format="%.4f")
    print(f"Total time {time.time() - t0:.0f} s")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(metrics.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
