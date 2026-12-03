"""Step 1: build the one-row-per-subsample table and run the data checks.

Outputs (in outputs/):
  sample_table.csv        one row per subsample CSV: identifiers, Brix target,
                          matched white/dark reference + time gap, and the
                          18 raw, 18 white-referenced and 18 dark/white features
  reference_scans.csv     one row per reference scan with its mean spectrum
  reference_matching.csv  per collection day and device: reference used, gap
  data_audit.md           every check below, written out

Run from the repo folder:  python src/01_build_sample_table.py
"""
import numpy as np
import pandas as pd

from brix_common import (ABSDW_COLS, ABSW_COLS, CHANNELS, DATA_DIR, OUT_DIR, RAW_COLS,
                         SMALL_GROUPS, VARIETY_ORDER, WAVELENGTH_NM, dark_white_absorbance,
                         load_references, load_subsamples, match_reference, white_absorbance)

# Fruit and file counts given in the project brief (Sec. 2), used as a check.
EXPECTED = {  # variety_label: (fruit IDs, subsample CSVs)
    "Red guava": (67, 136), "White guava": (85, 170), "Thai guava": (4, 11),
    "White": (3, 7), "Indian": (1, 2), "Neelam": (27, 54), "Totapuri": (26, 62),
}
# Loose plausibility limits for the Brix target of fresh guava and mango.
BRIX_PLAUSIBLE = (2.0, 35.0)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    print(f"Reading data from {DATA_DIR}")
    samples, readings = load_subsamples()
    refs = load_references()

    # --- Reference matching (same device + channel, latest scan at or before the sample)
    samples = samples.join(match_reference(samples, refs, "white"))
    samples = samples.join(match_reference(samples, refs, "dark"))
    samples["has_white_ref"] = samples["white_ref_file"].notna()
    samples["uncertain_small_group"] = samples["variety_label"].isin(SMALL_GROUPS)

    # --- Absorbance features (eqs. 2 and 3), computed from the averaged spectra
    ref_spec = refs.set_index("ref_file")[RAW_COLS]
    I = samples[RAW_COLS].to_numpy()
    W = ref_spec.reindex(samples["white_ref_file"]).to_numpy()   # NaN rows if unmatched
    D = ref_spec.reindex(samples["dark_ref_file"]).to_numpy()
    absW = white_absorbance(I, W)
    absDW = dark_white_absorbance(I, D, W)
    absW[~samples["has_white_ref"].to_numpy()] = np.nan
    absDW[~(samples["has_white_ref"] & samples["dark_ref_file"].notna()).to_numpy()] = np.nan
    samples[ABSW_COLS] = absW
    samples[ABSDW_COLS] = absDW
    matched = samples["has_white_ref"].to_numpy()
    samples["n_negative_absW"] = np.where(matched, (absW < 0).sum(axis=1), 0)
    samples["n_invalid_absDW"] = np.where(matched, np.isnan(absDW).sum(axis=1), 0)

    # --- Quality-control flags (rule-based, decided before any modelling)
    # below_dark: at least half of the channels are at or below the matched
    #   dark scan, i.e. the sensor saw almost no light (instrument fault).
    # brighter_than_white_visible: at least 6 of the 11 visible channels
    #   (410-680 nm) are brighter than the matched white (negative absW);
    #   points to stray light or a changed set-up rather than fruit chemistry.
    # Flagged files stay in the table but are left out of spectral models.
    visible = [c for c in ABSW_COLS if int(c.split("_")[1]) < 700]
    below_dark = np.where(np.isnan(D), False, I <= D).mean(axis=1) >= 0.5
    bright = (samples[visible] < 0).sum(axis=1).to_numpy() >= 6
    flags = []
    for i, s in enumerate(samples.itertuples()):
        f = []
        if not s.has_white_ref:
            f.append("no_white_ref")
        if below_dark[i]:
            f.append("below_dark")
        if bright[i]:
            f.append("brighter_than_white_visible")
        if s.n_readings != 30:
            f.append("short_file")   # informational only; still usable
        flags.append(";".join(f))
    samples["qc_flags"] = flags
    samples["spectral_qc_pass"] = samples["has_white_ref"] & ~below_dark & ~bright

    # --- Column order for the auditable table
    id_cols = ["fruit", "variety", "variety_label", "variant_original", "fruit_id", "fruit_uid",
               "subsample", "source_file", "brix", "n_readings", "device_id", "channel_id",
               "scan_time", "white_ref_file", "white_ref_time", "white_gap_hours",
               "dark_ref_file", "dark_ref_time", "dark_gap_hours", "has_white_ref",
               "qc_flags", "spectral_qc_pass", "uncertain_small_group", "brix_constant_in_file", "n_missing_intensity",
               "n_nonpositive_intensity", "n_repeated_rows", "n_negative_absW", "n_invalid_absDW"]
    table = samples[id_cols + RAW_COLS + ABSW_COLS + ABSDW_COLS]
    table.to_csv(OUT_DIR / "sample_table.csv", index=False, float_format="%.6g")
    refs.to_csv(OUT_DIR / "reference_scans.csv", index=False, float_format="%.6g")

    # --- Matching summary per collection day and device
    samples["scan_date"] = samples["scan_time"].dt.date.astype(str)
    match_summary = (samples.groupby(["scan_date", "device_id"])
                     .agg(n_subsamples=("source_file", "size"),
                          varieties=("variety_label", lambda s: ", ".join(sorted(s.unique()))),
                          white_ref=("white_ref_file", lambda s: ", ".join(sorted(s.dropna().unique())) or "NONE"),
                          gap_days_min=("white_gap_hours", lambda s: s.min() / 24),
                          gap_days_max=("white_gap_hours", lambda s: s.max() / 24))
                     .reset_index())
    match_summary.to_csv(OUT_DIR / "reference_matching.csv", index=False, float_format="%.2f")

    write_audit(samples, readings, refs, match_summary)
    print(f"Wrote {len(table)} rows to {OUT_DIR / 'sample_table.csv'}")


def per_nm(counts: pd.Series) -> str:
    """Format counts indexed by feature name (e.g. absW_730) as '730nm: 12, ...'."""
    return "{" + ", ".join(f"{c.split('_')[1]}nm: {n}" for c, n in counts.items() if n) + "}"


def write_audit(samples, readings, refs, match_summary) -> None:
    lines = ["# Data audit", ""]
    add = lines.append

    # 1. Counts against the brief
    counts = (samples.groupby("variety_label")
              .agg(fruits=("fruit_uid", "nunique"), files=("source_file", "size"),
                   brix_mean=("brix", "mean"), brix_sd=("brix", "std"),
                   brix_min=("brix", "min"), brix_max=("brix", "max"))
              .reindex(VARIETY_ORDER))
    counts["expected_fruits"] = [EXPECTED[v][0] for v in counts.index]
    counts["expected_files"] = [EXPECTED[v][1] for v in counts.index]
    add("## 1. Files and fruits per variety (vs. project brief)")
    add("```"); add(counts.round(2).to_string()); add("```")
    ok = (counts["fruits"].eq(counts["expected_fruits"]) & counts["files"].eq(counts["expected_files"])).all()
    add(f"All counts match the brief: {ok}. Total {samples['fruit_uid'].nunique()} fruits, {len(samples)} files.")
    shared = set(samples.loc[samples.fruit == 'Guava', 'fruit_id']) & set(samples.loc[samples.fruit == 'Mango', 'fruit_id'])
    add(f"Fruit numbers used by both guava and mango: {len(shared)} -> fruits are keyed by fruit type + number.")
    subs = samples.groupby("fruit_uid").size().value_counts().sort_index()
    add(f"Subsamples per fruit: {subs.to_dict()}")
    add("")

    # 2. Readings per file and target
    add("## 2. Readings per file and the Brix target")
    add(f"Readings per file: {samples['n_readings'].value_counts().sort_index().to_dict()}")
    short = samples.loc[samples["n_readings"] != 30, ["source_file", "n_readings"]]
    add(f"Files without 30 readings: {short.to_dict('records')}")
    add(f"Brix constant within every file: {samples['brix_constant_in_file'].all()}")
    lo, hi = BRIX_PLAUSIBLE
    bad = samples[(samples.brix < lo) | (samples.brix > hi)]
    add(f"Brix outside plausible range {BRIX_PLAUSIBLE}: {len(bad)} files")
    per_fruit = samples.groupby("fruit_uid")["brix"].agg(["nunique", lambda s: s.max() - s.min()])
    per_fruit.columns = ["n_distinct", "range"]
    multi = per_fruit[samples.groupby("fruit_uid").size() > 1]
    add(f"Fruits whose sides have different Brix values: {(multi.n_distinct > 1).sum()} of {len(multi)} "
        f"(median side-to-side range {multi['range'].median():.2f}, max {multi['range'].max():.2f} Brix)")
    add("")

    # 3. Intensity checks
    add("## 3. Intensity checks")
    add(f"Missing intensity values: {int(samples['n_missing_intensity'].sum())}")
    np_files = samples[samples.n_nonpositive_intensity > 0]
    add(f"Files with zero/negative raw intensities: {len(np_files)} "
        f"{np_files[['source_file', 'n_nonpositive_intensity']].to_dict('records')}")
    zero_ch = (readings[CHANNELS] <= 0).sum()
    add(f"  ... by channel: {zero_ch[zero_ch > 0].to_dict()}")
    add(f"Reading rows that exactly repeat an earlier row in the same file: "
        f"{int(samples['n_repeated_rows'].sum())} rows in {(samples.n_repeated_rows > 0).sum()} files "
        f"(reading_id values are all unique: {readings['reading_id'].is_unique})")
    spectra = samples[RAW_COLS].round(6)
    add(f"Files with identical mean spectra (duplicate files): {int(spectra.duplicated().sum())}")
    within_cv = (readings.groupby("source_file")[CHANNELS].std() / readings.groupby("source_file")[CHANNELS].mean())
    add(f"Median within-file coefficient of variation across channels: {within_cv.median().median():.4f}")
    add(f"Max raw intensity in samples: {readings[CHANNELS].max().max():.0f}; "
        f"max in white references: {refs.loc[refs.kind == 'white', RAW_COLS].max().max():.0f}")
    add("")

    # 4. Reference scans
    add("## 4. Reference scans")
    add(f"{(refs.kind == 'white').sum()} white + {(refs.kind == 'dark').sum()} dark; "
        f"readings per scan: {refs['n_readings'].unique().tolist()}; "
        f"filename agrees with CSV device/channel/date: {refs['filename_matches_csv'].all()}")
    odd = refs[(refs.kind == "white") & refs.variant_field.str.contains("Dark")]
    add(f"White scans whose 'variant' field says Dark (filename label used instead): {odd['ref_file'].tolist()}")
    add("")
    add("## 5. Reference matching (latest white at or before the scan, same device/channel)")
    add("```"); add(match_summary.round(2).to_string(index=False)); add("```")
    unmatched = samples[~samples.has_white_ref]
    add(f"Subsamples with no earlier white on their device: {len(unmatched)} "
        f"{unmatched['source_file'].tolist()}")
    gaps = samples["white_gap_hours"] / 24
    add(f"Gap to matched white (days): median {gaps.median():.1f}, max {gaps.max():.1f}; "
        f"same day (<1 day): {(gaps < 1).sum()}, more than 7 days: {(gaps > 7).sum()}")
    add("")

    # 6. Absorbance
    m = samples[samples.has_white_ref]
    neg = (m[ABSW_COLS] < 0)
    add("## 6. White-referenced absorbance (eq. 2) and dark/white version (eq. 3)")
    add(f"Negative absW values: {int(neg.values.sum())} of {neg.size} subsample-channel values, "
        f"in {(neg.any(axis=1)).sum()} of {len(m)} subsamples")
    by_ch = neg.sum()
    add(f"  ... by wavelength: {per_nm(by_ch)}")
    by_var = neg.any(axis=1).groupby(m["variety_label"]).sum()
    add(f"  ... subsamples affected by variety: {by_var[by_var > 0].to_dict()}")
    inv = m[ABSDW_COLS].isna()
    add(f"absDW excluded (numerator or denominator <= 0): {int(inv.values.sum())} values "
        f"in {(inv.any(axis=1)).sum()} files; by wavelength: "
        f"{per_nm(inv.sum())}")
    ok = m[m.spectral_qc_pass]
    add(f"  ... after QC: absDW excluded {int(ok[ABSDW_COLS].isna().values.sum())} values in "
        f"{(ok[ABSDW_COLS].isna().any(axis=1)).sum()} of {len(ok)} files; negative absW "
        f"{int((ok[ABSW_COLS] < 0).values.sum())} values")
    add("")

    # 7. Quality-control flags
    add("## 7. Quality-control flags")
    flagged = samples[samples.qc_flags != ""]
    add("```")
    add(flagged.assign(scan_date=flagged.scan_time.dt.date.astype(str))
        .groupby(["qc_flags", "scan_date", "device_id"])
        .agg(files=("source_file", "size"), fruits=("fruit_uid", "nunique"),
             varieties=("variety_label", lambda s: ", ".join(sorted(s.unique()))))
        .to_string())
    add("```")
    passed = samples[samples.spectral_qc_pass]
    add(f"Files passing spectral QC: {len(passed)} of {len(samples)} "
        f"({passed.fruit_uid.nunique()} of {samples.fruit_uid.nunique()} fruits)")
    add("```")
    add(passed.groupby("variety_label").agg(fruits=("fruit_uid", "nunique"), files=("source_file", "size"))
        .reindex(VARIETY_ORDER).to_string())
    add("```")

    (OUT_DIR / "data_audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
