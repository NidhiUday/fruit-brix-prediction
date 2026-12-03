"""Step 3: first spectral model, PLS regression, with nested fruit-grouped CV.

For each fruit type and feature set (raw mean intensity, white-referenced
absorbance absW):
  outer loop  the five saved fruit-grouped folds (outputs/folds.csv), shared
              with the baselines, so all models are scored on the same fruits
  inner loop  5-fold GroupKFold on the TRAINING fruits only, to choose the
              number of PLS components (1-15) by RMSE
PLSRegression(scale=True) centres and scales X using the training data of
each fit only, so no test information leaks into preprocessing.
Outer test scores are never used to choose anything.

Outputs (in outputs/):
  pls_predictions.csv  held-out predictions with fruit IDs, folds, components
  pls_metrics.csv      RMSE / MAE / R2 per fruit type and per variety
  pls_components.csv   number of components chosen in each outer fold

Run after steps 1-2:  python src/03_pls.py
"""
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, GroupKFold

from brix_common import ABSW_COLS, OUT_DIR, RAW_COLS, SMALL_GROUPS, VARIETY_ORDER, regression_metrics

SEED = 2026
MAX_COMPONENTS = 15
FEATURE_SETS = {"raw": RAW_COLS, "absW": ABSW_COLS}


def fit_pls_inner_cv(X, y, groups) -> GridSearchCV:
    """Choose the PLS component count by grouped CV on the training data only."""
    inner = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(PLSRegression(scale=True),
                          {"n_components": list(range(1, MAX_COMPONENTS + 1))},
                          cv=inner, scoring="neg_root_mean_squared_error")
    return search.fit(X, y, groups=groups)


def main() -> None:
    t = pd.read_csv(OUT_DIR / "sample_table.csv")
    folds = pd.read_csv(OUT_DIR / "folds.csv")
    t = t[t["spectral_qc_pass"]].merge(folds[["fruit_uid", "outer_fold"]], on="fruit_uid",
                                       validate="many_to_one")

    preds, chosen = [], []
    for name, cols in FEATURE_SETS.items():
        if t[cols].isna().any().any():
            raise ValueError(f"Missing {name} features in QC-pass files")
        for fruit, ft in t.groupby("fruit"):
            for k in sorted(ft["outer_fold"].unique()):
                train, test = ft[ft["outer_fold"] != k], ft[ft["outer_fold"] == k]
                search = fit_pls_inner_cv(train[cols].to_numpy(), train["brix"].to_numpy(),
                                          train["fruit_uid"].to_numpy())
                n_comp = search.best_params_["n_components"]
                pred = np.ravel(search.predict(test[cols].to_numpy()))
                preds.append(test[["source_file", "fruit", "variety", "variety_label", "fruit_uid",
                                   "subsample", "outer_fold", "brix"]]
                             .assign(features=name, n_components=n_comp, pred=pred))
                chosen.append({"features": name, "fruit": fruit, "outer_fold": k,
                               "n_components": n_comp, "inner_rmse": -search.best_score_})
    preds = pd.concat(preds, ignore_index=True)
    chosen = pd.DataFrame(chosen)

    rows = []
    for (name, fruit), g in preds.groupby(["features", "fruit"]):
        fold_rmse = [regression_metrics(f["brix"], f["pred"])["rmse"] for _, f in g.groupby("outer_fold")]
        rows.append({"model": f"pls_{name}", "fruit": fruit, "level": "fruit", "group": fruit,
                     "n_files": len(g), "n_fruits": g["fruit_uid"].nunique(),
                     **regression_metrics(g["brix"], g["pred"]),
                     "fold_rmse_mean": np.mean(fold_rmse), "fold_rmse_sd": np.std(fold_rmse, ddof=1),
                     "uncertain": False})
        for v in [v for v in VARIETY_ORDER if v in set(g["variety_label"])]:
            gv = g[g["variety_label"] == v]
            rows.append({"model": f"pls_{name}", "fruit": fruit, "level": "variety", "group": v,
                         "n_files": len(gv), "n_fruits": gv["fruit_uid"].nunique(),
                         **regression_metrics(gv["brix"], gv["pred"]),
                         "fold_rmse_mean": np.nan, "fold_rmse_sd": np.nan,
                         "uncertain": v in SMALL_GROUPS})
    metrics = pd.DataFrame(rows)

    preds.to_csv(OUT_DIR / "pls_predictions.csv", index=False, float_format="%.4f")
    metrics.to_csv(OUT_DIR / "pls_metrics.csv", index=False, float_format="%.4f")
    chosen.to_csv(OUT_DIR / "pls_components.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 140):
        print(chosen.pivot_table(index=["features", "fruit"], columns="outer_fold", values="n_components"))
        print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
