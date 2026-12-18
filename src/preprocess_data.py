import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# Step 1: Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

# Step 2: Select input features
X = df[
    [
        "area",
        "bhk",
        "property_type",
        "location_clean"
    ]
]

# Step 3: Separate numerical and categorical columns
numerical_features = ["area", "bhk"]

categorical_features = [
    "property_type",
    "location_clean"
]

# Step 4: Handle missing numerical values
numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

# Step 5: Handle categorical features
categorical_transformer = Pipeline(
    steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# Step 6: Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("Preprocessing pipeline created successfully!")
print(preprocessor)
