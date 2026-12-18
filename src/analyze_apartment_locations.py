import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

apartments = df[
    df["property_type"] == "Apartment"
].copy()

apartments["price_per_area"] = (
    apartments["price"] / apartments["area"]
)

summary = apartments.groupby("location_clean").agg(
    Records=("price_per_area", "count"),
    Median_Price_Per_Area=("price_per_area", "median")
)

summary = summary[summary["Records"] >= 10]

print("\nTOP 15 APARTMENT LOCATIONS")
print(
    summary.sort_values(
        "Median_Price_Per_Area",
        ascending=False
    ).head(15).round(4)
)

print("\nBOTTOM 15 APARTMENT LOCATIONS")
print(
    summary.sort_values(
        "Median_Price_Per_Area"
    ).head(15).round(4)
)
