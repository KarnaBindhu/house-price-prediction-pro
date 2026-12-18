import pandas as pd

# Load dataset
df = pd.read_json("data/raw/price.json")

# Remove unnecessary spaces
df["location_clean"] = df["location"].str.strip()

# Count locations
location_counts = df["location_clean"].value_counts()

print("\nTOTAL UNIQUE LOCATIONS:")
print(location_counts.size)

print("\nTOP 20 LOCATIONS:")
print(location_counts.head(20))

print("\nSIMILAR LOCATION NAMES:")
for location in location_counts.index:
    if "mirkhanpet" in location.lower() or "meerkhanpet" in location.lower():
        print(location, ":", location_counts[location])
# Check location formatting
print("\nLOCATION QUALITY CHECK")

print("Missing locations:", df["location"].isna().sum())

print(
    "Locations with leading/trailing spaces:",
    (df["location"] != df["location"].str.strip()).sum()
)

print(
    "Locations with inconsistent capitalization:",
    (df["location"] != df["location"].str.title()).sum()
)

print("Empty locations:", (df["location"].str.strip() == "").sum())
# Display locations with inconsistent capitalization
print("\nLOCATIONS WITH INCONSISTENT CAPITALIZATION")

inconsistent = df[
    df["location"] != df["location"].str.title()
]

print(inconsistent["location"].value_counts())
# Standardize location capitalization
# Normalize location names for machine learning
df["location_clean"] = df["location"].str.strip().str.lower()

print("\nAFTER STANDARDIZATION")

print("Original unique locations:", df["location"].nunique())
print("Cleaned unique locations:", df["location_clean"].nunique())

print("\nTOP 10 CLEANED LOCATIONS")
print(df["location_clean"].value_counts().head(10))

# Inspect original and cleaned location names

print("\nLOCATION NAME CHANGES")

changes = df[df["location"] != df["location_clean"]]

print("Total changed records:", len(changes))

print(
    changes[["location", "location_clean"]]
    .drop_duplicates()
    .sort_values("location")
    .to_string(index=False)
)
