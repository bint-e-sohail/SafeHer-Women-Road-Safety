import geopandas as gpd
import pandas as pd
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

# District files
files = {
    "Narowal": "narowal.geojson",
    "Shakargarh": "shakargarh.geojson",
    "Zafarwal": "zafarwal.geojson"
}

road_data = []

print("\n========== SAFEHER DATA PREPARATION ==========\n")

for district, filename in files.items():

    file_path = DATA_DIR / filename

    if not file_path.exists():
        print(f"File not found: {filename}")
        continue

    try:
        gdf = gpd.read_file(file_path)

        if gdf.empty:
            print(f"{district}: No records found.")
            continue

        # Standardize coordinate system
        if gdf.crs is None:
            print(f"{district}: CRS missing. Please verify source coordinates.")
            continue

        gdf = gdf.to_crs(epsg=4326)

        # Add district information
        gdf["district"] = district
        gdf["source_file"] = filename

        # Calculate road length in kilometers
        projected = gdf.to_crs(epsg=32643)
        gdf["road_length_km"] = projected.geometry.length / 1000

        # Calculate representative coordinates
        points = projected.geometry.representative_point().to_crs(epsg=4326)

        gdf["longitude"] = points.x
        gdf["latitude"] = points.y

        road_data.append(gdf)

        print(f"{district}: {len(gdf)} records loaded.")

    except Exception as error:
        print(f"Error in {district}: {error}")

# Combine all districts
if not road_data:
    raise ValueError("No valid GeoJSON files were loaded.")

combined = gpd.GeoDataFrame(
    pd.concat(road_data, ignore_index=True),
    geometry="geometry",
    crs="EPSG:4326"
)

# Keep original records; report possible duplicate IDs
if "id" in combined.columns:
    duplicate_count = combined["id"].duplicated().sum()
    print(f"\nRepeated IDs found: {duplicate_count}")

# Save combined geographic data
geojson_path = OUTPUT_DIR / "safeher_roads.geojson"
combined.to_file(geojson_path, driver="GeoJSON")

# Save CSV with geometry represented as WKT
csv_data = pd.DataFrame(combined.drop(columns="geometry"))
csv_data["geometry_wkt"] = combined.geometry.to_wkt()

csv_path = OUTPUT_DIR / "safeher_dataset.csv"
csv_data.to_csv(csv_path, index=False)

# Final report
print("\n========== DATA PREPARATION COMPLETE ==========")
print(f"Total road records: {len(combined)}")
print(f"Total columns: {len(combined.columns)}")
print("\nDistrict-wise records:")
print(combined["district"].value_counts())

print("\nMissing values:")
print(combined.isnull().sum().to_string())

print(f"\nGeoJSON saved: {geojson_path}")
print(f"CSV saved: {csv_path}")
print("\nSafeHer data preparation finished!")