import pandas as pd

# Load dataset
df = pd.read_json("data/raw/price.json")

# Extract BHK count
df["bhk"] = df["bedrooms"].str.extract(r"(\d+)\s*BHK")

# Extract property type
df["property_type"] = df["bedrooms"].str.replace(
    r"^\d+\s*(BHK|RK)\s*",
    "",
    regex=True
)

# Display property type counts
print("\nPROPERTY TYPE COUNTS")
print(df["property_type"].value_counts())

# Display BHK counts
print("\nBHK COUNTS")
print(df["bhk"].value_counts().sort_index())

# Show sample records
print("\nSAMPLE DATA")
print(df[["bedrooms", "bhk", "property_type"]].head(10))

