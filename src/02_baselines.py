"""Step 2: fruit-grouped outer folds and the two no-spectra baselines.

Folds
  Five outer folds per fruit type, grouped by anonymous fruit (all sides of a
  fruit fall in the same fold) and stratified by variety so every fold sees
  each main variety. The assignment is saved and reused by every later model,
  so all methods are scored on exactly the same held-out fruits.

Baselines (brief, Sec. 4.2), refitted on each training split:
  fruit_mean    predict the training split's mean Brix for that fruit type
  variety_mean  predict the training split's mean Brix for the (harmonised)
                variety; falls back to the fruit mean if the variety is absent

Outputs (in outputs/):
  folds.csv                 fruit_uid -> outer_fold
  baseline_predictions.csv  held-out predictions with fruit IDs and fold numbers
  baseline_metrics.csv      RMSE / MAE / R2 per fruit type and per variety

Run after step 1:  python src/02_baselines.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from brix_common import OUT_DIR, SMALL_GROUPS, VARIETY_ORDER, regression_metrics

N_FOLDS = 5
SEED = 2026


def make_folds(t: pd.DataFrame) -> pd.DataFrame:
    """Assign every fruit (not every file) to one of N_FOLDS outer folds."""
    fruits = t.groupby("fruit_uid").agg(fruit=("fruit", "first"), label=("variety_label", "first")).reset_index()
    # Groups with fewer fruits than folds cannot be stratified; pool them.
    fruits["strat"] = np.where(fruits["label"].isin(SMALL_GROUPS), "small", fruits["label"])
    out = []
    for fruit, g in fruits.groupby("fruit"):
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        g = g.reset_index(drop=True)
        fold = np.empty(len(g), dtype=int)
        for k, (_, test_idx) in enumerate(cv.split(g, g["strat"], groups=g["fruit_uid"])):
            fold[test_idx] = k + 1
        out.append(g.assign(outer_fold=fold)[["fruit_uid", "fruit", "outer_fold"]])
    return pd.concat(out, ignore_index=True)


def predict_baselines(t: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold predictions for both baselines; `t` must carry outer_fold."""
    preds = []
    for fruit, ft in t.groupby("fruit"):
        for k in sorted(ft["outer_fold"].unique()):
            train, test = ft[ft["outer_fold"] != k], ft[ft["outer_fold"] == k]
            fruit_mean = train["brix"].mean()
            variety_means = train.groupby("variety")["brix"].mean()
            preds.append(test.assign(
                pred_fruit_mean=fruit_mean,
                pred_variety_mean=test["variety"].map(variety_means).fillna(fruit_mean).to_numpy()))
    return pd.concat(preds).sort_index()


def score(p: pd.DataFrame, subset: str) -> pd.DataFrame:
    rows = []
    for model in ["fruit_mean", "variety_mean"]:
        col = f"pred_{model}"
        for fruit, g in p.groupby("fruit"):
            fold_rmse = [regression_metrics(f["brix"], f[col])["rmse"] for _, f in g.groupby("outer_fold")]
            rows.append({"subset": subset, "model": model, "fruit": fruit, "level": "fruit", "group": fruit,
                         "n_files": len(g), "n_fruits": g["fruit_uid"].nunique(),
                         **regression_metrics(g["brix"], g[col]),
                         "fold_rmse_mean": np.mean(fold_rmse), "fold_rmse_sd": np.std(fold_rmse, ddof=1),
                         "uncertain": False})
            for v in [v for v in VARIETY_ORDER if v in set(g["variety_label"])]:
                gv = g[g["variety_label"] == v]
                rows.append({"subset": subset, "model": model, "fruit": fruit, "level": "variety", "group": v,
                             "n_files": len(gv), "n_fruits": gv["fruit_uid"].nunique(),
                             **regression_metrics(gv["brix"], gv[col]),
                             "fold_rmse_mean": np.nan, "fold_rmse_sd": np.nan,
                             "uncertain": v in SMALL_GROUPS})
    return pd.DataFrame(rows)


def main() -> None:
    t = pd.read_csv(OUT_DIR / "sample_table.csv")
    folds = make_folds(t)
    folds.to_csv(OUT_DIR / "folds.csv", index=False)
    t = t.merge(folds[["fruit_uid", "outer_fold"]], on="fruit_uid", validate="many_to_one")

    # Score on all files, and on the files that pass spectral QC (the set the
    # spectral models will use, so this is the benchmark they must beat).
    pred_all = predict_baselines(t)
    pred_qc = predict_baselines(t[t["spectral_qc_pass"]])
    keep = ["source_file", "fruit", "variety", "variety_label", "fruit_uid", "subsample",
            "outer_fold", "brix", "pred_fruit_mean", "pred_variety_mean"]
    pd.concat([pred_all[keep].assign(subset="all_files"),
               pred_qc[keep].assign(subset="spectral_qc_pass")]) \
        .to_csv(OUT_DIR / "baseline_predictions.csv", index=False, float_format="%.4f")
    metrics = pd.concat([score(pred_all, "all_files"), score(pred_qc, "spectral_qc_pass")])
    metrics.to_csv(OUT_DIR / "baseline_metrics.csv", index=False, float_format="%.4f")

    print("Fruits per outer fold:\n", folds.pivot_table(index="outer_fold", columns="fruit",
                                                       values="fruit_uid", aggfunc="count"))
    with pd.option_context("display.width", 140):
        print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
