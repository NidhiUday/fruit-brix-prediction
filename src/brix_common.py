"""Shared code for the fruit-Brix project.

Every script imports from here: paths, the channel/wavelength map, reading the
instrument CSVs, matching reference scans, the absorbance features from the
project brief (eqs. 1-3), metrics and the plotting style.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_DIR = Path(__file__).resolve().parents[1]
# The dataset is not committed to git. By default it sits next to the repo
# folder; set the BRIX_DATA_DIR environment variable to use another location.
DATA_DIR = Path(os.environ.get("BRIX_DATA_DIR", REPO_DIR.parent / "organized_fruit_csvs-2"))
OUT_DIR = REPO_DIR / "outputs"
FIG_DIR = REPO_DIR / "figures"

# ---------------------------------------------------------------------------
# Spectral channels
# ---------------------------------------------------------------------------
# The 18 intensity columns in the order they appear in every CSV. This column
# order is already increasing wavelength; alphabetical order is NOT
# (R sits between H and I, S between I and J, and so on).
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R",
            "I", "S", "J", "T", "U", "V", "W", "K", "L"]
WAVELENGTH_NM = dict(zip(CHANNELS, [410, 435, 460, 485, 510, 535, 560, 585, 610,
                                    645, 680, 705, 730, 760, 810, 860, 900, 940]))
WAVELENGTHS = np.array([WAVELENGTH_NM[c] for c in CHANNELS])


def feature_names(prefix: str) -> list[str]:
    """Column names such as raw_410 ... raw_940, in wavelength order."""
    return [f"{prefix}_{WAVELENGTH_NM[c]}" for c in CHANNELS]


RAW_COLS = feature_names("raw")      # mean raw intensity (eq. 1)
ABSW_COLS = feature_names("absW")    # white-referenced absorbance (eq. 2)
ABSDW_COLS = feature_names("absDW")  # dark- and white-corrected absorbance (eq. 3)

# ---------------------------------------------------------------------------
# Fruit varieties
# ---------------------------------------------------------------------------
# Filename label -> harmonised variety. "White" and "White guava" are the same
# variety (brief, Sec. 2). The filename label is kept in its own column so the
# small "White" group can still be reported on its own.
HARMONISED_VARIETY = {
    "Red_guava": "Red guava",
    "White_guava": "White guava",
    "White": "White guava",
    "Thai_guava": "Thai guava",
    "Indian": "Indian",
    "Neelam": "Neelam",
    "Totapuri": "Totapuri",
}
# Filename-label groups that are too small for reliable per-variety numbers
# (brief, Sec. 4.5). Their results are reported but marked as uncertain.
SMALL_GROUPS = {"Indian", "Thai guava", "White"}

# Display order for tables and figures.
VARIETY_ORDER = ["Red guava", "White guava", "Thai guava", "White", "Indian", "Neelam", "Totapuri"]

SUBSAMPLE_RE = re.compile(r"^(?P<label>.+?)__fruit_(?P<fruit_id>\d+)__subsample_(?P<subsample>\d+)\.csv$")
REFERENCE_RE = re.compile(
    r"^(?P<kind>white|dark)_(?P<date>\d{4}-\d{2}-\d{2})_device_(?P<device>\d+)_channel_(?P<channel>\d+)\.csv$")


# ---------------------------------------------------------------------------
# Reading the CSVs
# ---------------------------------------------------------------------------
def read_scan(path: Path) -> pd.DataFrame:
    """Read one instrument export and parse its timestamps."""
    df = pd.read_csv(path)
    missing = [c for c in CHANNELS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing channel columns {missing}")
    df["received_at"] = pd.to_datetime(df["received_at"])
    return df


def _single_value(df: pd.DataFrame, col: str, name: str):
    values = df[col].unique()
    if len(values) != 1:
        raise ValueError(f"{name}: expected one value of {col}, found {list(values)}")
    return values[0]


def load_references(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per white/dark reference scan, with its averaged spectrum."""
    rows = []
    for path in sorted((data_dir / "reference").glob("*.csv")):
        m = REFERENCE_RE.match(path.name)
        if m is None:
            raise ValueError(f"Unexpected reference filename: {path.name}")
        df = read_scan(path)
        device = int(_single_value(df, "device_id", path.name))
        channel = int(_single_value(df, "channel_id", path.name))
        row = {
            "ref_file": path.name,
            "kind": m["kind"],                       # taken from the filename label
            "device_id": device,
            "channel_id": channel,
            "ref_time": df["received_at"].min(),
            "n_readings": len(df),
            "filename_matches_csv": (int(m["device"]) == device and int(m["channel"]) == channel
                                     and m["date"] == str(df["received_at"].min().date())),
            "variant_field": "|".join(df["variant"].astype(str).unique()),
            "notes_field": "|".join(df["sub_sample_notes"].dropna().astype(str).unique()),
        }
        row.update(dict(zip(RAW_COLS, df[CHANNELS].mean().to_numpy())))
        rows.append(row)
    return pd.DataFrame(rows)


def load_subsamples(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average each subsample CSV into one row (eq. 1).

    Returns (table, readings): `table` has one row per subsample CSV;
    `readings` keeps every individual reading row for the data checks.
    """
    rows, readings = [], []
    for fruit in ["Guava", "Mango"]:
        for path in sorted((data_dir / fruit).glob("*.csv")):
            m = SUBSAMPLE_RE.match(path.name)
            if m is None:
                raise ValueError(f"Unexpected subsample filename: {path.name}")
            df = read_scan(path)
            spec = df[CHANNELS]
            source_file = f"{fruit}/{path.name}"
            fruit_id = int(m["fruit_id"])
            row = {
                "fruit": fruit,
                "variety": HARMONISED_VARIETY[m["label"]],
                "variety_label": m["label"].replace("_", " "),
                "variant_original": "|".join(df["variant"].astype(str).unique()),
                "fruit_id": fruit_id,
                # Fruit numbers restart for mango, so the fruit type is part of the key.
                "fruit_uid": f"{fruit}_{fruit_id:04d}",
                "subsample": int(m["subsample"]),
                "source_file": source_file,
                "brix": float(df["brix_value"].iloc[0]),
                "brix_constant_in_file": df["brix_value"].nunique() == 1,
                "n_readings": len(df),
                "device_id": int(_single_value(df, "device_id", path.name)),
                "channel_id": int(_single_value(df, "channel_id", path.name)),
                "scan_time": df["received_at"].min(),
                "n_missing_intensity": int(spec.isna().sum().sum()),
                "n_nonpositive_intensity": int((spec <= 0).sum().sum()),
                "n_repeated_rows": int(spec.duplicated().sum()),
            }
            row.update(dict(zip(RAW_COLS, spec.mean().to_numpy())))
            rows.append(row)
            readings.append(df[["reading_id", *CHANNELS]].assign(source_file=source_file))
    return pd.DataFrame(rows), pd.concat(readings, ignore_index=True)


# ---------------------------------------------------------------------------
# Reference matching and absorbance (brief, Sec. 3)
# ---------------------------------------------------------------------------
def match_reference(samples: pd.DataFrame, refs: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Matching rule: for each subsample, take the latest `kind` ('white' or
    'dark') scan from the SAME device_id and channel_id that was taken at or
    before the subsample's first reading. If none exists, leave it empty: the
    subsample is flagged, never matched to another device's reference.
    """
    cand = refs[refs["kind"] == kind]
    out = []
    for s in samples.itertuples():
        c = cand[(cand["device_id"] == s.device_id) & (cand["channel_id"] == s.channel_id)
                 & (cand["ref_time"] <= s.scan_time)]
        if c.empty:
            out.append((None, pd.NaT, np.nan))
            continue
        best = c.loc[c["ref_time"].idxmax()]
        gap_hours = (s.scan_time - best["ref_time"]).total_seconds() / 3600
        out.append((best["ref_file"], best["ref_time"], gap_hours))
    return pd.DataFrame(out, index=samples.index,
                        columns=[f"{kind}_ref_file", f"{kind}_ref_time", f"{kind}_gap_hours"])


def white_absorbance(I: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Eq. 2: A = -log10(I / W). NaN unless both intensities are positive.
    Negative values (sample brighter than its white) are kept, not clipped."""
    with np.errstate(divide="ignore", invalid="ignore"):
        A = -np.log10(I / W)
    return np.where((I > 0) & (W > 0), A, np.nan)


def dark_white_absorbance(I: np.ndarray, D: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Eq. 3: A = -log10((I - D) / (W - D)). NaN unless numerator and
    denominator are both positive."""
    num, den = I - D, W - D
    with np.errstate(divide="ignore", invalid="ignore"):
        A = -np.log10(num / den)
    return np.where((num > 0) & (den > 0), A, np.nan)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else np.nan,
    }


# ---------------------------------------------------------------------------
# Plot style (same colours for the same variety in every figure)
# ---------------------------------------------------------------------------
VARIETY_COLORS = {
    "Red guava": "#257de0",
    "White guava": "#f47230",
    "Thai guava": "#00b894",
    "White": "#f2a600",
    "Indian": "#ee7fac",
    "Neelam": "#008a17",
    "Totapuri": "#6a4ce2",
}
# Ordered blue steps for dated lines (earliest = lightest).
DATE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def set_plot_style() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.5,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })
