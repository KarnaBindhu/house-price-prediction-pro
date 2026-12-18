import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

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

# Step 4: Define numerical features
numerical_features = ["area", "bhk"]

# Step 5: Define categorical features
categorical_features = [
    "property_type",
    "location_clean"
]

# Step 6: Numerical preprocessing
numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

# Step 7: Categorical preprocessing
categorical_transformer = Pipeline(
    steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# Step 8: Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Step 9: Fit using training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Step 10: Transform testing data
X_test_processed = preprocessor.transform(X_test)

# Step 11: Display results
print("ORIGINAL TRAINING SHAPE:", X_train.shape)
print("PROCESSED TRAINING SHAPE:", X_train_processed.shape)

print("\nORIGINAL TESTING SHAPE:", X_test.shape)
print("PROCESSED TESTING SHAPE:", X_test_processed.shape)

print("\nMISSING VALUES AFTER PREPROCESSING:")
print(
    "Training:",
    np.isnan(X_train_processed.data).sum()
)

print(
    "Testing:",
    np.isnan(X_test_processed.data).sum()
)

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")
