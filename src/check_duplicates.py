import pandas as pd

# Load dataset
df = pd.read_json("data/raw/price.json")

# Ignore index because it is only a serial number
property_data = df.drop(columns=["index"])

# Count unique property combinations
unique_properties = property_data.drop_duplicates()

# Count how many times each combination appears
frequency = property_data.value_counts()

# Display results
print("TOTAL RECORDS:", len(property_data))
print("UNIQUE PROPERTY COMBINATIONS:", len(unique_properties))
print("EXTRA DUPLICATE RECORDS:", property_data.duplicated().sum())

print("\nHOW MANY TIMES DO RECORDS REPEAT?")
print(frequency.value_counts().sort_index())

print("\nMOST FREQUENTLY REPEATED RECORDS")
print(frequency.head(10))
