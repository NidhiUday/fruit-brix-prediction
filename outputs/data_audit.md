# Data audit

## 1. Files and fruits per variety (vs. project brief)
```
               fruits  files  brix_mean  brix_sd  brix_min  brix_max  expected_fruits  expected_files
variety_label                                                                                        
Red guava          67    136       9.48     1.22      7.10     12.10               67             136
White guava        85    170      12.55     1.82      5.50     16.70               85             170
Thai guava          4     11       8.09     0.93      6.90      9.30                4              11
White               3      7      10.67     0.57     10.10     11.40                3               7
Indian              1      2       6.25     0.35      6.00      6.50                1               2
Neelam             27     54      25.69     2.80     18.39     30.10               27              54
Totapuri           26     62      16.71     2.26     10.90     21.46               26              62
```
All counts match the brief: True. Total 213 fruits, 442 files.
Fruit numbers used by both guava and mango: 53 -> fruits are keyed by fruit type + number.
Subsamples per fruit: {1: 1, 2: 195, 3: 17}

## 2. Readings per file and the Brix target
Readings per file: {10: 1, 30: 441}
Files without 30 readings: [{'source_file': 'Mango/Neelam__fruit_0044__subsample_02.csv', 'n_readings': 10}]
Brix constant within every file: True
Brix outside plausible range (2.0, 35.0): 0 files
Fruits whose sides have different Brix values: 206 of 212 (median side-to-side range 0.50, max 9.51 Brix)

## 3. Intensity checks
Missing intensity values: 0
Files with zero/negative raw intensities: 2 [{'source_file': 'Guava/Indian__fruit_0160__subsample_01.csv', 'n_nonpositive_intensity': 13}, {'source_file': 'Guava/Indian__fruit_0160__subsample_02.csv', 'n_nonpositive_intensity': 14}]
  ... by channel: {'D': 27}
Reading rows that exactly repeat an earlier row in the same file: 661 rows in 46 files (reading_id values are all unique: True)
Files with identical mean spectra (duplicate files): 0
Median within-file coefficient of variation across channels: 0.0026
Max raw intensity in samples: 10069; max in white references: 11101

## 4. Reference scans
9 white + 9 dark; readings per scan: [30]; filename agrees with CSV device/channel/date: True
White scans whose 'variant' field says Dark (filename label used instead): ['white_2026-08-01_device_1_channel_1.csv']

## 5. Reference matching (latest white at or before the scan, same device/channel)
```
 scan_date  device_id  n_subsamples                          varieties                               white_ref  gap_days_min  gap_days_max
2026-07-30          1             2                             Indian                                    NONE           NaN           NaN
2026-08-01          1            12                   Neelam, Totapuri white_2026-08-01_device_1_channel_1.csv          0.06          0.10
2026-08-01          2            10                   Neelam, Totapuri white_2026-08-01_device_2_channel_2.csv          0.07          0.09
2026-08-05          1            11                           Totapuri white_2026-08-05_device_1_channel_1.csv          0.00          0.01
2026-08-06          1            11                           Totapuri white_2026-08-06_device_1_channel_1.csv          0.00          0.01
2026-08-10          1            30                           Totapuri white_2026-08-10_device_1_channel_1.csv          0.00          0.15
2026-08-13          2            42                             Neelam white_2026-08-13_device_2_channel_2.csv          0.00          0.10
2026-09-09          1            10             Red guava, White guava white_2026-09-09_device_1_channel_1.csv          0.01          0.03
2026-09-09          2            18       Red guava, Thai guava, White white_2026-09-09_device_2_channel_2.csv          0.01          0.03
2026-09-10          1             9 Red guava, Thai guava, White guava white_2026-09-09_device_1_channel_1.csv          0.83          0.85
2026-09-24          1            23             Red guava, White guava white_2026-09-09_device_1_channel_1.csv         14.86         14.89
2026-09-24          2            23             Red guava, White guava white_2026-09-09_device_2_channel_2.csv         14.84         15.05
2026-09-25          1            40             Red guava, White guava white_2026-09-09_device_1_channel_1.csv         15.86         16.10
2026-09-25          2            39             Red guava, White guava white_2026-09-09_device_2_channel_2.csv         15.86         16.10
2026-09-26          1            40             Red guava, White guava white_2026-09-09_device_1_channel_1.csv         17.00         17.04
2026-09-26          2            40             Red guava, White guava white_2026-09-09_device_2_channel_2.csv         16.99         17.05
2026-09-28          1            82             Red guava, White guava white_2026-09-09_device_1_channel_1.csv         18.83         19.08
```
Subsamples with no earlier white on their device: 2 ['Guava/Indian__fruit_0160__subsample_01.csv', 'Guava/Indian__fruit_0160__subsample_02.csv']
Gap to matched white (days): median 15.9, max 19.1; same day (<1 day): 153, more than 7 days: 287

## 6. White-referenced absorbance (eq. 2) and dark/white version (eq. 3)
Negative absW values: 1366 of 7920 subsample-channel values, in 375 of 440 subsamples
  ... by wavelength: {410nm: 5, 435nm: 5, 460nm: 8, 485nm: 8, 510nm: 8, 535nm: 8, 610nm: 9, 680nm: 9, 730nm: 261, 760nm: 103, 810nm: 139, 860nm: 278, 900nm: 359, 940nm: 166}
  ... subsamples affected by variety: {'Neelam': 43, 'Red guava': 124, 'Thai guava': 11, 'Totapuri': 38, 'White': 7, 'White guava': 152}
absDW excluded (numerator or denominator <= 0): 665 values in 187 files; by wavelength: {410nm: 182, 435nm: 28, 460nm: 41, 485nm: 27, 510nm: 26, 535nm: 26, 560nm: 46, 585nm: 26, 610nm: 27, 645nm: 26, 680nm: 26, 705nm: 26, 730nm: 26, 760nm: 26, 810nm: 27, 860nm: 27, 900nm: 26, 940nm: 26}
  ... after QC: absDW excluded 197 values in 161 of 406 files; negative absW 1260 values

## 7. Quality-control flags
```
                                                  files  fruits               varieties
qc_flags                    scan_date  device_id                                       
below_dark                  2026-09-25 2             26      13  Red guava, White guava
brighter_than_white_visible 2026-09-10 1              8       4   Red guava, Thai guava
no_white_ref                2026-07-30 1              2       1                  Indian
short_file                  2026-08-13 2              1       1                  Neelam
```
Files passing spectral QC: 406 of 442 (197 of 213 fruits)
```
               fruits  files
variety_label               
Red guava        61.0  122.0
White guava      78.0  156.0
Thai guava        2.0    5.0
White             3.0    7.0
Indian            NaN    NaN
Neelam           27.0   54.0
Totapuri         26.0   62.0
```
