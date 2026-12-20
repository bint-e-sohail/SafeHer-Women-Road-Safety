import os
import geopandas as gpd
import pandas as pd
import osmnx as ox

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SAFETY_DIR = os.path.join(DATA_DIR, "safety_data")

os.makedirs(SAFETY_DIR, exist_ok=True)

# Original road files define the geographic search areas
district_files = {
    "Narowal": "narowal.geojson",
    "Shakargarh": "shakargarh.geojson",
    "Zafarwal": "zafarwal.geojson"
}

# OSM tags: results are the union of these tags
tags = {
    "amenity": "police",
    "building": True,
    "shop": True,
    "highway": "street_lamp",
    "man_made": "surveillance",
    "surveillance": True,
    "lit": "yes"
}

ox.settings.use_cache = True
ox.settings.requests_timeout = 180

all_data = []

for district, filename in district_files.items():

    path = os.path.join(DATA_DIR, filename)

    if not os.path.exists(path):
        print("Missing road file:", filename)
        continue

    print(f"\nDownloading OSM data for {district}...")

    roads = gpd.read_file(path)

    if roads.crs is None:
        print("Skipped: CRS missing in", filename)
        continue

    roads = roads.to_crs("EPSG:4326")

    minx, miny, maxx, maxy = roads.total_bounds

    bbox = (minx, miny, maxx, maxy)

    try:
        features = ox.features_from_bbox(
            bbox=bbox,
            tags=tags
        )

        if features.empty:
            print("No mapped safety features found.")
            continue

        features = features.reset_index()
        features["source_district"] = district

        all_data.append(features)

        print("Features downloaded:", len(features))

    except Exception as error:
        print("Download problem:", district, error)


if not all_data:
    raise RuntimeError(
        "No OSM features downloaded. Check internet and try again."
    )

data = gpd.GeoDataFrame(
    pd.concat(all_data, ignore_index=True),
    geometry="geometry",
    crs="EPSG:4326"
)

# Remove repeated OSM elements across overlapping district areas
if "element" in data.columns and "id" in data.columns:
    data = data.drop_duplicates(
        subset=["element", "id"]
    )

def has_tag(column):
    if column not in data.columns:
        return pd.Series(False, index=data.index)

    return (
        data[column].notna()
        & data[column].astype(str).str.lower().ne("no")
    )

categories = {
    "police_stations.geojson":
        data["amenity"].eq("police")
        if "amenity" in data.columns else has_tag("amenity") & False,

    "buildings.geojson": has_tag("building"),

    "shops.geojson": has_tag("shop"),

    "streetlights.geojson":
        data["highway"].eq("street_lamp")
        if "highway" in data.columns else has_tag("highway") & False,

    "cctv.geojson":
        has_tag("man_made") & data["man_made"].eq("surveillance")
        if "man_made" in data.columns
        else has_tag("surveillance") & False
}

# Save each category separately
for filename, mask in categories.items():

    subset = data.loc[mask].copy()

    if subset.empty:
        print(filename, "- no mapped records found")
        continue

    # Convert list/dictionary attributes to text for GeoJSON compatibility
    for col in subset.columns:
        if col != "geometry":
            subset[col] = subset[col].apply(
                lambda value: str(value)
                if isinstance(value, (list, dict))
                else value
            )

    output_path = os.path.join(SAFETY_DIR, filename)

    subset.to_file(
        output_path,
        driver="GeoJSON",
        index=False
    )

    print(filename, ":", len(subset), "records saved")

# Also save roads tagged as lit=yes
if "lit" in data.columns:
    lit_roads = data[
        data["lit"].astype(str).str.lower().eq("yes")
    ].copy()

    if not lit_roads.empty:
        lit_roads.to_file(
            os.path.join(SAFETY_DIR, "lit_roads.geojson"),
            driver="GeoJSON",
            index=False
        )

print("\nOSM DOWNLOAD FINISHED!")
print("Data folder:", SAFETY_DIR)
print("OpenStreetMap attribution: © OpenStreetMap contributors")