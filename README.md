# Predicting fruit Brix from multispectral readings

DA5410 project, IIT Madras. Regression models that predict the measured
total soluble solids (°Brix) of guava and mango from 18-channel spectral
readings, validated without fruit leakage.

## Data

The dataset is not stored in this repository. Place the course folder
`organized_fruit_csvs-2/` (with `Guava/`, `Mango/` and `reference/`) next to
this repository folder, or point to it with an environment variable:

```bash
export BRIX_DATA_DIR=/path/to/organized_fruit_csvs-2
```

## How to run

Python 3.10 or newer, scikit-learn 1.6 or newer.

```bash
pip install -r requirements.txt
python src/01_build_sample_table.py   # sample table, reference matching, QC, data audit
python src/02_baselines.py            # fruit-grouped outer folds + no-spectra baselines
python src/03_pls.py                  # PLS with nested fruit-grouped CV
python src/04_figures.py              # figures (reads outputs of steps 1-3)
python src/05_model_comparison.py     # week 2: 7 model families, nested CV (~10 min on 10 cores)
python src/06_week2_figures.py        # week 2 summary table and figures
```

## Pipeline (week 1)

| Step | Script | What it does |
|---|---|---|
| 1 | `src/01_build_sample_table.py` | Averages each subsample CSV into one 18-channel spectrum, matches white/dark references, computes absorbance features, applies QC flags, writes the data audit |
| 2 | `src/02_baselines.py` | Five fruit-grouped outer folds per fruit type (saved for all later models); fruit-mean and variety-mean baselines |
| 3 | `src/03_pls.py` | PLS on raw and white-referenced features; component count chosen by inner GroupKFold on training fruits only |
| 4 | `src/04_figures.py` | Representative spectra; intensity per file by date with QC flags; PLS actual vs. predicted |

## Model comparison (week 2)

| Step | Script | What it does |
|---|---|---|
| 5 | `src/05_model_comparison.py` | PLS, PCR, ridge, kernel ridge, SVR, random forest and gradient boosting, each searched over 4 feature sets (raw, log raw, `absW`, `absDW` without 410 nm) × SNV on/off × its own hyperparameter grid (800 configurations per setting). Three settings: spectra only, spectra + one-hot variety, one model per main variety. In every outer fold, each family's configuration and the overall *Selected* family are chosen by inner GroupKFold on training fruits only. 95% fruit-cluster bootstrap intervals for the RMSE difference from the variety-mean baseline |
| 6 | `src/06_week2_figures.py` | Summary table; ΔRMSE forest plot; diagnostics (within-variety signal, residuals by date and device) |

Result: from spectra alone every family is worse than the variety-mean
baseline; given the variety, the Selected model matches it but does not beat
it (every bootstrap interval contains zero).

Shared code (paths, channel/wavelength map, loading, matching, metrics) is in
`src/brix_common.py`.

### Decisions fixed before modelling

- **Fruit key:** fruit numbers restart for mango, so a fruit is `fruit type + number`
  (`fruit_uid`, e.g. `Guava_0042`). All sides of a fruit are always in the same fold.
- **Reference matching:** for each subsample, the latest white (and dark) scan with
  the same `device_id` and `channel_id` taken at or before the subsample's first
  reading. No fallback to another device; unmatched subsamples are flagged.
- **Features:** `raw_*` = mean intensity (eq. 1), `absW_*` = −log10(I/W) (eq. 2,
  primary), `absDW_*` = −log10((I−D)/(W−D)) (eq. 3, comparison). Negative absorbance
  values are kept unchanged.
- **QC flags** (files stay in the table, `spectral_qc_pass` marks those used for
  spectral models):
  - `below_dark`: at least half the channels at or below the matched dark scan
  - `brighter_than_white_visible`: at least 6 of the 11 visible channels (410–680 nm)
    brighter than the matched white
  - `no_white_ref`: no earlier white scan on the same device
- **Varieties:** `White` and `White guava` are harmonised to one variety (`variety`);
  the filename label is kept in `variety_label`. Thai guava, White and Indian are
  marked as uncertain small groups.

## Outputs

| File | Contents |
|---|---|
| `outputs/sample_table.csv` | One row per subsample: identifiers, Brix, matched references and time gaps, QC flags, 18 raw + 18 `absW` + 18 `absDW` features |
| `outputs/data_audit.md` | All data checks, written out |
| `outputs/reference_scans.csv` | One row per reference scan with its mean spectrum |
| `outputs/reference_matching.csv` | Reference used and time gap per collection day and device |
| `outputs/folds.csv` | `fruit_uid` → outer fold (used by every model) |
| `outputs/baseline_predictions.csv` | Held-out baseline predictions with fruit IDs and fold numbers |
| `outputs/baseline_metrics.csv` | RMSE, MAE and R² per fruit type and per variety |
| `outputs/pls_predictions.csv` | Held-out PLS predictions with fruit IDs, fold numbers and chosen components |
| `outputs/pls_metrics.csv` | PLS RMSE, MAE and R² per fruit type and per variety |
| `outputs/pls_components.csv` | Component count chosen in each outer fold |
| `outputs/week2_predictions.csv` | Held-out predictions of every family and the Selected model, per setting |
| `outputs/week2_selection.csv` | Per outer fold: chosen family, its settings and the inner RMSE of every family |
| `outputs/week2_metrics.csv` | RMSE, MAE, R² pooled and within main variety |
| `outputs/week2_bootstrap.csv` | ΔRMSE vs. the variety-mean baseline with 95% fruit-cluster bootstrap intervals |
| `outputs/week2_summary.csv` | Report table: baselines and every family per setting on identical files |
| `figures/` | Figures used in the reports |
| `report/week1/`, `report/week2/` | Weekly progress reports (NeurIPS 2026 format) |
