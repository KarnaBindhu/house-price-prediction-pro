import pandas as pd

df = pd.read_json("data/raw/price.json")

df["location_clean"] = df["location"].str.strip().str.lower()

plots = df[
    df["bedrooms"] == "Residential Plot"
].copy()

plots["price_per_area"] = plots["price"] / plots["area"]

groups = [
    ("kandi", 1800, 399),
    ("mirkhanpet", 2196, 341),
    ("meerkhanpet", 1980, 231),
    ("mirkhanpet", 1233, 130),
    ("abids", 1056, 4.5)
]

for location, area, suspicious_price in groups:

    print("\n" + "=" * 60)
    print("LOCATION:", location)
    print("AREA:", area)

    records = plots[
        (plots["location_clean"] == location) &
        (plots["area"] == area)
    ]

    print(
        records[
            ["price", "price_per_area"]
        ].sort_values("price").round(4).to_string(index=False)
    )

    normal = records[
        records["price"] != suspicious_price
    ]["price_per_area"]

    suspicious = records[
        records["price"] == suspicious_price
    ]["price_per_area"]

    if len(normal) > 0 and len(suspicious) > 0:

        print("\nNORMAL MEDIAN PRICE PER AREA:",
              round(normal.median(), 4))

        print("SUSPICIOUS PRICE PER AREA:",
              round(suspicious.iloc[0], 4))
