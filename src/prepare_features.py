import pandas as pd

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

# Step 3: Select target
y = df["price"]

# Step 4: Display features
print("\nINPUT FEATURES (X)")
print(X.head())

print("\nTARGET (y)")
print(y.head())

# Step 5: Display shapes
print("\nFEATURE SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

# Step 6: Check missing values
print("\nMISSING VALUES IN FEATURES")
print(X.isnull().sum())
