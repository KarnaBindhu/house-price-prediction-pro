import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

plots = df[df["property_type"] == "Residential Plot"].copy()

print("\nMOST COMMON PLOT AREA VALUES")

area_counts = plots["area"].value_counts()

print(area_counts.head(20).to_string())

print("\nPLOT AREA FREQUENCY SUMMARY")

print("Total plot records:", len(plots))
print("Unique area values:", plots["area"].nunique())
print("Records below 300:", (plots["area"] < 300).sum())
print("Records from 300 to 500:", (
    (plots["area"] >= 300) & (plots["area"] <= 500)
).sum())

print("\nMOST COMMON SMALL PLOT AREAS")

small_plots = plots[plots["area"] < 300]

print(
    small_plots["area"]
    .value_counts()
    .head(15)
    .to_string()
)
