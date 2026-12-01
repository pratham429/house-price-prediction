"""
generate_data.py
-----------------
Generates a synthetic, realistic housing dataset with property features and
location data, saved to data/housing.csv.

Replace this file's output with your own real dataset (same column names,
or update src/train.py's COLUMN CONFIG section) to use real data instead.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 2000

# ---- Location data: a handful of neighborhoods with different price levels ----
neighborhoods = ["Downtown", "Suburbia", "Riverside", "Hillcrest", "Old Town", "Greenfield"]
neighborhood_base_price = {
    "Downtown": 480000,
    "Suburbia": 320000,
    "Riverside": 410000,
    "Hillcrest": 520000,
    "Old Town": 275000,
    "Greenfield": 350000,
}
neighborhood_choice = np.random.choice(neighborhoods, size=N, p=[0.18, 0.22, 0.15, 0.12, 0.18, 0.15])

# ---- Property features ----
sqft = np.random.normal(1800, 650, N).clip(450, 6000)
bedrooms = np.random.choice([1, 2, 3, 4, 5, 6], size=N, p=[0.05, 0.18, 0.32, 0.28, 0.12, 0.05])
bathrooms = np.clip(np.round(bedrooms * 0.6 + np.random.normal(0, 0.6, N)), 1, 5)
year_built = np.random.randint(1920, 2024, N)
house_age = 2024 - year_built
lot_size = np.random.normal(6500, 2500, N).clip(1000, 25000)
garage_spaces = np.random.choice([0, 1, 2, 3], size=N, p=[0.15, 0.30, 0.45, 0.10])
distance_to_city_center_km = np.random.exponential(8, N).clip(0.2, 45)
school_rating = np.clip(np.random.normal(6.5, 1.8, N), 1, 10)
crime_rate_index = np.clip(np.random.normal(40, 18, N), 1, 100)
has_renovation = np.random.choice([0, 1], size=N, p=[0.75, 0.25])

# Latitude/longitude jitter around a fictional city center per neighborhood
neighborhood_coords = {
    "Downtown": (40.7128, -74.0060),
    "Suburbia": (40.7580, -73.9855),
    "Riverside": (40.6892, -74.0445),
    "Hillcrest": (40.7306, -73.9352),
    "Old Town": (40.7050, -74.0100),
    "Greenfield": (40.7440, -73.9800),
}
lat = np.array([neighborhood_coords[n][0] for n in neighborhood_choice]) + np.random.normal(0, 0.01, N)
lon = np.array([neighborhood_coords[n][1] for n in neighborhood_choice]) + np.random.normal(0, 0.01, N)

# ---- Price generation (ground-truth relationship + noise) ----
base = np.array([neighborhood_base_price[n] for n in neighborhood_choice])
price = (
    base
    + sqft * 145
    + bedrooms * 8000
    + bathrooms * 6000
    - house_age * 900
    + lot_size * 4
    + garage_spaces * 7000
    - distance_to_city_center_km * 2200
    + school_rating * 9000
    - crime_rate_index * 800
    + has_renovation * 18000
    + np.random.normal(0, 35000, N)  # noise
)
price = price.clip(60000, None)

# ---- Inject a bit of realistic messiness for the cleaning step ----
df = pd.DataFrame({
    "sqft": sqft.round(0),
    "bedrooms": bedrooms.astype(int),
    "bathrooms": bathrooms.astype(int),
    "year_built": year_built,
    "house_age": house_age,
    "lot_size": lot_size.round(0),
    "garage_spaces": garage_spaces,
    "distance_to_city_center_km": distance_to_city_center_km.round(2),
    "school_rating": school_rating.round(1),
    "crime_rate_index": crime_rate_index.round(1),
    "has_renovation": has_renovation,
    "neighborhood": neighborhood_choice,
    "latitude": lat.round(5),
    "longitude": lon.round(5),
    "price": price.round(0),
})

# Missing values
for col in ["bathrooms", "school_rating", "lot_size"]:
    missing_idx = np.random.choice(df.index, size=int(0.03 * N), replace=False)
    df.loc[missing_idx, col] = np.nan

# Duplicate rows
df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)

# A few outliers
outlier_idx = np.random.choice(df.index, size=5, replace=False)
df.loc[outlier_idx, "price"] = df.loc[outlier_idx, "price"] * 4

df.to_csv("data/housing.csv", index=False)
print(f"Saved data/housing.csv with {len(df)} rows and {len(df.columns)} columns.")
