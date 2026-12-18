import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 1: Load dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

# Step 2: Separate features and target
X = df[
    ["area", "bhk", "property_type", "location_clean"]
]

y = df["price"]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Step 4: Load trained model
model = joblib.load("models/random_forest.pkl")
# Step 5: Predict test data
predictions = model.predict(X_test)

# Step 6: Calculate evaluation metrics
mae = mean_absolute_error(y_test, predictions)

rmse = mean_squared_error(
    y_test,
    predictions
) ** 0.5

r2 = r2_score(y_test, predictions)

# Step 7: Display results
print("\nMODEL EVALUATION RESULTS")

print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2 SCORE:", round(r2, 3))

# Step 8: Compare actual and predicted prices
# Step 8: Analyze prediction errors

error_analysis = X_test.copy()

error_analysis["Actual Price"] = y_test
error_analysis["Predicted Price"] = predictions

error_analysis["Absolute Error"] = abs(
    error_analysis["Actual Price"]
    - error_analysis["Predicted Price"]
)

# Sort by largest prediction errors
error_analysis = error_analysis.sort_values(
    by="Absolute Error",
    ascending=False
)

print("\nTOP 10 LARGEST PREDICTION ERRORS")

print(
    error_analysis.head(10).round(2).to_string()
)
# Step 9: Analyze training data by property type

training_analysis = X_train.copy()

training_analysis["price"] = y_train

category_stats = training_analysis.groupby(
    "property_type"
)["price"].agg(
    ["count", "median", "mean", "max"]
)

print("\nTRAINING DATA PRICE ANALYSIS BY PROPERTY TYPE")

print(
    category_stats.sort_values(
        by="max",
        ascending=False
    ).round(2).to_string()
)
# Step 10: Evaluate predictions by property type

error_analysis["Property Type"] = X_test["property_type"]

type_errors = error_analysis.groupby(
    "Property Type"
)["Absolute Error"].agg(
    ["count", "mean", "median", "max"]
)

print("\nPREDICTION ERRORS BY PROPERTY TYPE")

print(
    type_errors.sort_values(
        by="mean",
        ascending=False
    ).round(2).to_string()
)
# Step 11: Analyze villa prices in training data

villa_data = training_analysis[
    training_analysis["property_type"] == "Villa"
]

print("\nVILLA PRICE DISTRIBUTION IN TRAINING DATA")

print(
    villa_data["price"].describe().round(2)
)

print("\nVILLAS WITH PRICE ABOVE 500")

print(
    villa_data[villa_data["price"] > 500]
    [["area", "bhk", "price"]]
    .sort_values(by="price", ascending=False)
    .to_string(index=False)
)

print("\nNUMBER OF EXPENSIVE VILLAS")

print("Above 500:", (villa_data["price"] > 500).sum())
print("Above 1000:", (villa_data["price"] > 1000).sum())
print("Above 1500:", (villa_data["price"] > 1500).sum())
# Step 12: Inspect expensive villas in test data

test_villas = error_analysis[
    error_analysis["property_type"] == "Villa"
].copy()

test_villas = test_villas.sort_values(
    by="Actual Price",
    ascending=False
)

print("\nALL VILLA PREDICTIONS - HIGHEST PRICE FIRST")

print(
    test_villas[
        [
            "area",
            "bhk",
            "location_clean",
            "Actual Price",
            "Predicted Price",
            "Absolute Error"
        ]
    ].round(2).to_string()
)

# Step 13: Check duplicate records across training and testing data

training_records = training_analysis[
    ["area", "bhk", "property_type", "location_clean", "price"]
].copy()

testing_records = error_analysis[
    ["area", "bhk", "property_type", "location_clean", "Actual Price"]
].copy()

# Rename columns so both datasets have matching names
testing_records = testing_records.rename(
    columns={"Actual Price": "price"}
)

# Find identical records in both datasets
overlap = training_records.merge(
    testing_records,
    on=["area", "bhk", "property_type", "location_clean", "price"],
    how="inner"
)

print("\nTRAINING-TESTING DUPLICATE ANALYSIS")

print("Training records:", len(training_records))
print("Testing records:", len(testing_records))
print("Identical records appearing in both:", len(overlap))

print("\nEXAMPLES OF OVERLAPPING RECORDS")

print(overlap.head(10).to_string(index=False))
