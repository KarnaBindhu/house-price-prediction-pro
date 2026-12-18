import pandas as pd

raw = pd.read_json("data/raw/price.json")

raw["property_type"] = raw["bedrooms"].str.extract(
    r"(Apartment|Villa|Independent House|Residential Plot|Independent Floor)",
    expand=False
)

raw["bhk"] = pd.to_numeric(
    raw["bedrooms"].str.extract(r"(\d+)", expand=False),
    errors="coerce"
)

raw["location_clean"] = raw["location"].str.strip().str.lower()

groups = [
    ("kandi", 1800),
    ("mirkhanpet", 2196),
    ("meerkhanpet", 1980),
    ("mirkhanpet", 1233),
    ("abids", 1056)
]

for location, area in groups:

    print("\n" + "=" * 65)
    print("LOCATION:", location, "| AREA:", area)

    records = raw[
        (raw["location_clean"] == location) &
        (raw["area"] == area)
    ]

    print(
        records[
            ["index", "bedrooms", "location", "area", "price"]
        ].sort_values("price").to_string(index=False)
    )
