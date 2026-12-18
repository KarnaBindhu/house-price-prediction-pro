# Hyderabad House Price Prediction

A Machine Learning project that predicts residential property prices in Hyderabad using property area, BHK, property type, and location.

## Project Overview

This project demonstrates a practical Machine Learning workflow, including data exploration, preprocessing, feature engineering, model comparison, evaluation, error analysis, and automated testing.

## Dataset

- Source: [Hugging Face - Saathwik56/houseprice](https://huggingface.co/datasets/Saathwik56/houseprice)
- Original records: 3,660
- Target variable: Price

**Note:** The dataset documentation does not clearly establish the units of price and area. Predictions use the original dataset's price units.

## Features

| Feature | Description |
|---|---|
| Area | Property area |
| BHK | Number of bedrooms |
| Property Type | Apartment, Villa, Residential Plot, etc. |
| Location | Property location |

## Technologies

- Python, Pandas, NumPy
- Matplotlib
- Scikit-learn
- Random Forest and Extra Trees
- Joblib
- Pytest
- Streamlit (planned)

## Machine Learning Workflow

1. Dataset collection
2. Exploratory Data Analysis
3. Data quality analysis
4. Data preprocessing
5. Feature engineering
6. Model training
7. Model comparison
8. Hyperparameter tuning
9. Model evaluation
10. Error analysis
11. Automated testing

## Model Performance

Current leading model: Log-transformed Extra Trees Regressor.

Evaluation used a group-aware train-test split.

| Metric | Result |
|---|---:|
| Training records | 2,979 |
| Testing records | 681 |
| MAE | 32.405 |
| RMSE | 106.217 |
| R² Score | 0.757 |

### Model Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Median Baseline | 87.510 | 223.660 | -0.079 |
| Random Forest | 37.140 | 121.238 | 0.683 |
| Extra Trees | 32.405 | 106.217 | 0.757 |
| Tuned Extra Trees | 34.442 | 121.720 | 0.680 |

These results represent one holdout evaluation and do not guarantee performance on future listings.

## Project Structure

```text
house-price-prediction-pro/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── reports/
│   └── figures/
├── src/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md

```

## Installation

Install dependencies using `pip install -r requirements.txt`.

## Run the Project

Train the model: `python src/train_model.py`

Save the model: `python src/save_model.py`

Generate a prediction: `python src/predict.py`

## Automated Testing

Run tests using `python -m pytest tests/ -v`.

## Limitations

- Price and area units are not verified.
- Property age, floor, amenities, and furnishing details are unavailable.
- Predictions are experimental estimates, not professional property valuations.

## Future Improvements

- Build an interactive Streamlit web application.
- Improve data quality and feature engineering.
- Deploy the application online.

## Author

KarnaBindhu

GitHub: https://github.com/KarnaBindhu
