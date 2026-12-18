import pandas as pd

# Step 1: Load original dataset
df = pd.read_json("data/raw/price.json")

print("ORIGINAL DATA SHAPE:", df.shape)

# Step 2: Remove unnecessary index column
df = df.drop(columns=["index"])

# Step 3: Clean location names
df["location_clean"] = (
    df["location"]
    .str.strip()
    .str.lower()
)

# Step 4: Extract BHK count
df["bhk"] = df["bedrooms"].str.extract(r"(\d+)\s*BHK")
# Convert BHK into numeric values
df["bhk"] = pd.to_numeric(df["bhk"], errors="coerce")
# Step 5: Extract property type
df["property_type"] = df["bedrooms"].str.replace(
    r"^\d+\s*(BHK|RK)\s*",
    "",
    regex=True
)

# Step 6: Remove unnecessary original bedrooms column
df = df.drop(columns=["bedrooms"])

# Step 7: Display cleaned data
print("\nCLEANED DATA SAMPLE")
print(df.head())

print("\nCLEANED DATA INFORMATION")
print(df.info())

print("\nMISSING VALUES")
print(df.isnull().sum())

# Step 8: Save cleaned dataset
df.to_csv("data/processed/cleaned_houses.csv", index=False)

print("\nCleaned dataset saved successfully!")
