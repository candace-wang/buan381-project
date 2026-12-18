# BUAN / ECON 381 — Data codebook and cleaning record

**Project:** Leveraging AI to Build an Interactive Predictive Analytics Experience  
**Student:** Candace Wang  
**Instructor:** Dr. Levkoff  
**Stage:** Approved datasets; cleaned analysis files and pre-model validation  
**Data preparation date:** December 17, 2026

## 1. Dataset and file inventory

| Task | Original UCI CSV (preserved) | Cleaned analysis CSV | Raw dimensions* | Cleaned dimensions* |
|---|---|---|---:|---:|
| Regression | `real_estate_uci_raw.csv` | `real_estate_uci_clean.csv` | 414 × 8 | 414 × 6 |
| Classification | `raisin_uci_raw.csv` | `raisin_uci_clean.csv` | 900 × 8 | 900 × 5 |

*Dimensions are observations × physical CSV columns; both cleaned files include one administrative identifier. There are five analysis variables in the regression file (three predictors, one descriptive category, one response) and four in the classification file (three predictors and one response).

Original CSV files were downloaded from UCI's official data endpoints. They are preserved without modification; the cleaned files are separate UTF-8 CSVs, with column names suitable for R, Python and JavaScript. The cleaning script, `prepare_data.py`, reproduces the cleaned files using Python's standard library. Source record ordering is preserved through cleaning (no train/holdout assignments have been made).

## 2. Regression — Real Estate Valuation

### Data card and provenance

- **Prediction problem:** Predict residential property price per unit area from house age, distance to the nearest mass rapid transit (MRT) station, and nearby convenience-store count to inform real estate valuation and pricing decisions.
- **Source:** Yeh, I.-C. (2018). *Real Estate Valuation* [Dataset]. UCI Machine Learning Repository. [Dataset documentation](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set); [DOI 10.24432/C5J30W](https://doi.org/10.24432/C5J30W).
- **Original data endpoint:** <https://archive.ics.uci.edu/static/public/477/data.csv>
- **Collection method and period:** Historical real estate market transaction records collected from Xindian (Sindian) District, New Taipei City, Taiwan. The raw transaction dates span 2012–2013 (numeric codes 2012.667 through 2013.583); the dataset was deposited in UCI in 2018. The exact data extraction date is not specified in UCI's description. A row is one property transaction, not necessarily one unique property.
- **Sample size:** 414 usable observations, 6 original candidate predictors, one outcome and one source row identifier. Cleaned: 414 rows and 6 physical columns.
- **License:** Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); credit the original creator and UCI, and identify modifications.

### Cleaned variable dictionary

| Cleaned variable | Original field | Type and role | Units | Definition |
|---|---|---|---|---|
| `row_id` | No | Integer, administrative ID only | None | Original row identifier from 1 to 414, preserved solely for tracing records and matching partitions. |
| `transaction_year` | X1 transaction date | Categorical, descriptive only | Calendar year | Integer part of the source transaction-date code; labels 2012 or 2013. Treat as a category even though it is stored using digits. |
| `house_age_years` | X2 house age | Numeric, continuous predictor | Years | Age of the property at the time of the recorded transaction. |
| `mrt_distance_m` | X3 distance to the nearest MRT station | Numeric, continuous predictor | Meters | Distance from the property to the nearest MRT station. |
| `convenience_store_count` | X4 number of convenience stores | Numeric, discrete predictor | Stores | Number of convenience stores within the local walking area. |
| `price_per_ping_10k_ntd` | Y house price of unit area | Numeric, continuous output | NT$10,000 per ping | Recorded sale price per unit of floor area; one ping is approximately 3.3 m². |

### Cleaning and feature-selection record

| Order | Action | Reason / effect |
|---:|---|---|
| 1 | Verify raw CSV hash, column names and row count. | Confirm original UCI input and retain the untouched copy. |
| 2 | Check for blank or missing values and nonfinite numeric values. | None found; no imputation or missing-value deletion. |
| 3 | Check exact duplicate observations (excluding ID), unique IDs, and basic valid numeric domains. | No exact duplicate raw observations or repeated cleaned analysis rows. IDs are unique. Nonnegative property age and distance, nonnegative integer store count, positive prices. No records dropped. Multiple properties/transactions may share some values; not automatically duplicates. |
| 4 | Preserve `No` as `row_id`. | Replication and traceability only; never a predictor or an analysis variable. |
| 5 | Derive `transaction_year = floor(X1 transaction date)`. | Creates a meaningful category for the required color-by-category scatter plot. This derived category is for descriptive charts, not a model input. The full fractional date is not included in the cleaned file. |
| 6 | Rename X2, X3, X4 and Y as listed in the variable dictionary. | Clear names, preserve original values, units and decimal precision. |
| 7 | Exclude X5 latitude and X6 longitude from the analysis file. | Keep the agreed three predictors, emphasize interpretable location-accessibility measures, and avoid embedding precise geographic coordinates in the activity. Coordinates are not intrinsically leakage; they are excluded by design. |
| 8 | Preserve all rows, including extreme observations. | No arbitrary outlier removal or winsorization, no sorting, no resampling, no transformation of outcome. |

**Rows removed:** 0. **Rows remaining:** 414.  
**Missing values:** 0. **Imputations:** 0. **Exact repeated cleaned records excluding ID:** 0.

### Pre-model verification

| Numeric analysis variable | Mean | Median | Sample SD | Minimum | Maximum |
|---|---:|---:|---:|---:|---:|
| House age (years) | 17.712560 | 16.100000 | 11.392485 | 0 | 43.8 |
| MRT distance (m) | 1083.885689 | 492.231300 | 1262.109595 | 23.38284 | 6488.021 |
| Convenience-store count | 4.094203 | 4 | 2.945562 | 0 | 10 |
| Unit-area price (NT$10,000/ping) | 37.980193 | 38.450000 | 13.606488 | 7.6 | 117.5 |

Transaction year counts: **2012 = 126; 2013 = 288**.

Pearson correlations with output: MRT distance −0.6736128554; convenience-store count +0.5710049111; house age −0.2105670463. MRT distance has the largest absolute correlation among the agreed numeric predictors and is the key input for the two bivariate regression segments. The pre-approval scatter plot showed a downward, flattening relationship.

The descriptive statistics are calculated over the whole cleaned file and use the sample standard deviation (denominator n−1). They are descriptive checks, **not estimates of scaling parameters used within models**.

### Prediction-time leakage check

House age, MRT distance, and count of nearby convenience stores can be known prior to valuation, provided they describe the property and amenities as of the relevant valuation time. The sale price is the response and must never be included as an input. Neither `row_id`, transaction year, nor omitted coordinates may be entered into any of the agreed models. The time-limited, local sample does not establish causality or performance on future periods or in other cities. Repeated properties may create dependence across a random split; this is a limitation of the course-specified random validation, not grounds to invent a property ID.

## 3. Classification — Raisin

### Data card and provenance

- **Prediction problem:** Predict whether a raisin is Besni or Kecimen from image-derived measurements of size and shape to support automated sorting and quality control.
- **Source:** Çınar, İ., Koklu, M., & Tasdemir, S. (2020). *Raisin* [Dataset]. UCI Machine Learning Repository. [Dataset documentation](https://archive.ics.uci.edu/dataset/850/raisin); [DOI 10.24432/C5660T](https://doi.org/10.24432/C5660T).
- **Original data endpoint:** <https://archive.ics.uci.edu/static/public/850/data.csv>
- **Collection method and period:** The researchers obtained images of 900 Turkish raisins (450 of each of two varieties). A controlled camera and lighting setup was used to photograph the samples; image-processing steps produced seven morphological measurements. The study was published in 2020, and the UCI dataset was donated in 2023. The exact image-capture dates were not reported; do not invent them. See Çınar, Koklu, and Tasdemir (2020), “Classification of Raisin Grains Using Machine Vision and Artificial Intelligence Methods,” *Gazi Journal of Engineering Sciences*, 6(3), 200–209, [DOI 10.30855/gmbd.2020.03.03](https://doi.org/10.30855/gmbd.2020.03.03).
- **Sample size:** 900 usable observations, seven original numeric candidate inputs and one variety label. Cleaned: 900 rows and 5 physical columns including newly assigned ID.
- **Unit of observation:** one photographed raisin grain.
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credit the original creators and UCI, and identify modifications.

### Cleaned variable dictionary

| Cleaned variable | Original field | Type and role | Units | Definition |
|---|---|---|---|---|
| `row_id` | Newly assigned | Integer, administrative ID only | None | One-based original CSV row position, 1 through 900. Preserved solely for traceability and validation. |
| `area_px` | Area | Numeric, integer predictor | Pixels (pixel count) | Number of pixels occupying the segmented raisin region. |
| `eccentricity` | Eccentricity | Numeric, continuous predictor | Unitless (0–1) | Eccentricity of an ellipse with the corresponding second moments; closer to 0 is more circular, closer to 1 is more elongated. |
| `extent` | Extent | Numeric, continuous predictor | Unitless proportion (0–1) | Fraction of the bounding rectangle occupied by the raisin region. |
| `variety` | Class | Binary categorical output, 0/1-coded | Class indicator | 0 = Kecimen; 1 = Besni. Class 1 is positive in all diagnostic displays. |

### Cleaning and feature-selection record

| Order | Action | Reason / effect |
|---:|---|---|
| 1 | Verify raw CSV hash, column names and row count. | Confirm original UCI input and retain the untouched copy. |
| 2 | Check blanks and missing-value tokens, nonfinite numeric values, exact duplicates, class labels and basic numeric domains. | None missing; no exact duplicate raw observations or repeated cleaned analysis rows. Area is positive; eccentricity and extent lie in [0,1]. |
| 3 | Assign `row_id` as the original one-based row position. | Stable identifier for joining exported partitions and replication outputs; never an input or analysis variable. |
| 4 | Rename Area, Eccentricity and Extent as in dictionary. | Preserve original measurements and decimal precision, and use readable names. |
| 5 | Recode original Class from Kecimen/Besni into `variety` = 0/1. | Exactly the two naturally recorded categories; no artificial dichotomization or threshold used to construct the output. |
| 6 | Exclude MajorAxisLength, MinorAxisLength, ConvexArea and Perimeter from the analysis file. | The three approved predictors represent size, shape elongation and region occupancy with a compact set; omitted features are still present in raw data and are not presumed leakage. |
| 7 | Preserve the original row order and all observations. | No deletion, imputation, outlier treatment, resampling, or class rebalancing. |

**Rows removed:** 0. **Rows remaining:** 900.  
**Missing values:** 0. **Imputations:** 0. **Exact repeated cleaned records excluding ID:** 0.

### Pre-model verification

| Numeric analysis variable | Mean | Median | Sample SD | Minimum | Maximum |
|---|---:|---:|---:|---:|---:|
| Area (pixels) | 87804.127778 | 78902 | 39002.111390 | 25387 | 235047 |
| Eccentricity | 0.781542 | 0.798846 | 0.090318 | 0.348729642 | 0.96212444 |
| Extent | 0.699508 | 0.707367 | 0.053468 | 0.379856115 | 0.835454545 |

| Class | Label | Count | Share |
|---|---|---:|---:|
| 0 | Kecimen | 450 | 50% |
| 1 | Besni | 450 | 50% |

Full-data majority-class accuracy benchmark = 50%; report the training-majority baseline and holdout accuracy for whichever partition is in use. A random classification split may not preserve these exact shares.

### Prediction-time leakage check

All three retained measurements can be extracted from an image before assigning a variety. The class label must never be used as a feature. The raw CSV is ordered by class, so `row_id` and original file order could reveal the target if used improperly. **Never use row ID as a predictor and never split the file sequentially**. Seeded random partitioning and random fold assignment are required. The dataset is balanced by design; these class proportions need not represent operational prevalence in food-processing facilities.

## 4. Analysis conventions for the interactive activity

- Treat row IDs as metadata: do not include them in model matrices, numeric summaries, scatter selectors, correlations, or tuning.
- In the regression task, analyze the four numeric fields and the categorical transaction year. Use year for category-level charts and coloring only.
- In the classification task, analyze the three numeric predictors and binary output. Show the output with a categorical bar chart and class balance. The 0/1-coded outcome may be included in the numeric correlation display as an explicitly labeled binary-coded Pearson (point-biserial for continuous inputs) association.
- Use the same three approved predictors for each multivariate regression candidate and each classification candidate.
- Default candidates: polynomial degrees 1–4 in MRT distance; natural cubic regression spline with three interior knots by default; three-input linear regression; three-input KNN regression with default k = 11. Classification: LPM, logit, probit, and three-input KNN classification with default k = 11.
- Default validation: seed 10 (professor's suggested initial seed), 70% training/30% holdout, five-fold cross-validation on training only. All models for a task must share exactly the same partition and folds. Export the row IDs with fold assignments to reproduce every result.
- Regression selection metric: RMSE in original price units. Classification selection metric: accuracy at a 0.5 threshold, with AUC and required diagnostic measures also reported. The holdout is for reporting, not model or tuning-value selection.
- No standardization or spline bases are baked into the clean CSV files. During modeling, calculate centering/scaling and spline knots using the training data only, separately within every cross-validation fold. Treat source unit and decimal precision correctly. Do not round intermediate calculations.
- For classification boundary slices in two dimensions, transparently hold the third predictor fixed (e.g., at its training median) rather than training different models with fewer inputs.
- Raw/clean file transformation is independent of the train/holdout split. No model has been fitted, and no benchmark or tuning results are claimed in this codebook.

## 5. Reproduce and check the cleaning

Using the original CSVs in the same directory:

```shell
python prepare_data.py --raw-dir . --output-dir cleaned-check
```

For the professor's repository layout, with `prepare_data.py` in `scripts/` and CSVs in `data/`, run from the repository root:

```shell
python3 scripts/prepare_data.py --raw-dir data --output-dir cleaned-check
```

Cleaning uses only the Python standard library. It checks the exact raw hashes and schema, validates numeric domains, writes new cleaned CSVs, prints counts, and verifies the raw files remain unchanged.

| Filename | SHA-256 checksum |
|---|---|
| real_estate_uci_raw.csv | `0730a5687ec285a3c2f9921a808855bd1bde21fc53e6377561cbdce2dda9cbb1` |
| raisin_uci_raw.csv | `175ecbc52d351e0e0d9aa00605de09425b3a4826c5db294fabcbc24bcba955ab` |
| real_estate_uci_clean.csv | `d8677245a12e708ac9748256d463fd098159896f81ff681e0996c9a4e740951b` |
| raisin_uci_clean.csv | `c2bda669e2212a99991514ecb985f8da42b18a44845c570b99891b38c55d9516` |

The project still requires the two separate replication scripts (R and Python) that reproduce the activity models, errors, and tuning tables. The cleaning script does not substitute for those scripts.
