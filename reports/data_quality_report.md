# House Price Prediction – Data Quality Report

## 1. Dataset Overview

- Dataset: Hyderabad House Price Dataset
- Original records: 3,660
- Original columns: 5
- Processed columns: 6
- Property categories include apartments, villas, independent houses and residential plots.

### Processed Features

| Feature | Description |
|---|---|
| location | Original location |
| price | Property listing price |
| area | Property area |
| location_clean | Normalized location text |
| bhk | Number of bedrooms |
| property_type | Type of property |

## 2. Missing Values

The original dataset exploration found no missing values in the raw five columns.

The processed dataset contains extracted BHK values. Missing BHK values are expected for residential plots and some studio apartments.

## 3. Duplicate Analysis

### Overall Dataset

- Total records: 3,660
- Unique combinations ignoring original index: 3,015
- Extra duplicate records: 645

### Residential Plot Analysis

- Total plot records: 1,617
- Unique exact combinations: 1,306
- Records involved in duplicates: 494
- Extra duplicate records: 311

Exact duplicates may represent repeated listings. Their physical-property identity cannot be confirmed.

### Duplicate Removal Experiment

A duplicate-aware GroupShuffleSplit was used.

| Measurement | Result |
|---|---:|
| Training records before removal | 2,979 |
| Training records after removal | 2,426 |
| Exact duplicates removed | 553 |
| Testing records | 681 |

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Original Extra Trees | 32.405 | 106.217 | 0.757 |
| Deduplicated Extra Trees | 31.933 | 106.693 | 0.754 |

Conclusion: Removing exact duplicates did not produce a consistent improvement across evaluation metrics. The original dataset is retained for now.

## 4. Suspicious Price Records

Nine residential plot records were flagged using a heuristic based on price per area compared with other records having the same location and area.

- Total residential plot records: 1,617
- Flagged records: 9
- Percentage flagged: 0.56%

These records were inspected against the original JSON dataset.

They were not removed because unusual prices do not automatically prove data-entry errors.

File: `data/processed/suspicious_plot_records.csv`

## 5. Area Investigation

- Original maximum area: 45,000
- Records with area above 5,000 were investigated.
- Residential plot areas showed a wide range.
- 79 residential plot records had area below 300.

Possible mixed measurement units were considered, but the dataset documentation has not confirmed the area unit.

No automatic area correction was performed.

## 6. Location Quality

The dataset contains hundreds of unique location names.

Potential spelling variations were identified, including:

- Meerkhanpet / Mirkhanpet
- Ameenpur / Aminpur
- Sadashivpet / Sadasivpet
- Kadthal / Kadtal

Text similarity alone does not prove that two names represent the same geographical location.

Original location values were retained.

## 7. Model Data Limitations

The available model features are:

- Area
- BHK
- Property type
- Location

Important information is missing, including:

- Property age
- Construction quality
- Floor number
- Furnishing
- Amenities
- Exact geographical position
- Property condition

These missing features may contribute to prediction errors.

## 8. Dataset Unit Uncertainty

The source dataset has not yet provided sufficient confirmation of:

- Price unit
- Area measurement unit

Therefore, model errors and predictions are expressed in the dataset's original price units.

No assumption is made that prices are in lakhs or areas are in square feet.

## 9. Current Data Preparation Decisions

1. Retain the original dataset.
2. Do not automatically delete suspicious prices.
3. Do not merge uncertain location spellings.
4. Do not assume area units.
5. Keep target-derived price-per-area calculations out of model features.
6. Continue evaluating models using duplicate-aware splits.

## 10. Overall Assessment

The dataset is usable for continued experimentation, but it has limitations involving repeated records, unusual prices, location consistency, and undocumented measurement units.

Further validation is required before treating predictions as reliable property valuations.
