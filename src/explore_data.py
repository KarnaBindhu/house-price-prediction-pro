import pandas as pd

# Step 1: Load dataset
df = pd.read_json("data/raw/price.json")

# Step 2: Display first 5 records
print("\nFIRST 5 RECORDS")
print(df.head())

# Step 3: Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# Step 4: Column information
print("\nDATASET INFORMATION")
print(df.info())

# Step 5: Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Step 6: Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())
