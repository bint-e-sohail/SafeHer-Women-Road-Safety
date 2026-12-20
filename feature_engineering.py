import geopandas as gpd
import pandas as pd
import numpy as np
import re
from pathlib import Path
from collections import Counter

print("\n========== SAFEHER FEATURE ENGINEERING ==========\n")

# Project paths
BASE_DIR = Path(__file__).resolve().parent

# Find the existing prepared dataset
possible_paths = [
    BASE_DIR / "output" / "safeher_dataset.csv",
    BASE_DIR / "models" / "output" / "safeher_dataset.csv"
]

INPUT_FILE = next(
    (p for p in possible_paths if p.exists()), None
)

if INPUT_FILE is None:
    raise FileNotFoundError(
        "safeher_dataset.csv not found. "
        "Check your output folder."
    )

OUTPUT_DIR = INPUT_FILE.parent
OUTPUT_FILE = OUTPUT_DIR / "safeher_engineered.csv"

# Load dataset
df = pd.read_csv(INPUT_FILE)

print("Original records:", len(df))
print("Original columns:", len(df.columns))

# --------------------------------
# 1. Road type classification
# --------------------------------

if "highway" in df.columns:
    df["road_type"] = df["highway"].fillna("unknown").astype(str)
else:
    df["road_type"] = "unknown"

def classify_road(value):
    value = str(value).lower()

    if value in ["motorway", "trunk", "primary"]:
        return "Major Road"
    elif value in ["secondary", "tertiary"]:
        return "Connecting Road"
    elif value in ["residential", "living_street"]:
        return "Residential Road"
    elif value in ["service", "track"]:
        return "Local / Service Road"
    elif value == "unknown" or value == "nan":
        return "Unknown"
    return "Other Road"

df["road_category"] = df["road_type"].apply(classify_road)

# --------------------------------
# 2. Road surface analysis
# --------------------------------

if "surface" in df.columns:
    df["surface_type"] = df["surface"].fillna("unknown").astype(str).str.lower()
else:
    df["surface_type"] = "unknown"

paved_surfaces = ["asphalt", "concrete", "paving_stones", "paved"]

df["is_paved"] = df["surface_type"].map(
    lambda x: True if x in paved_surfaces
    else False if x not in ["unknown", "nan", "none"]
    else pd.NA
).astype("boolean")

# --------------------------------
# 3. Speed limit extraction
# --------------------------------

def extract_speed(value):
    if pd.isna(value):
        return np.nan

    match = re.search(r"\d+", str(value))

    if match:
        return float(match.group())

    return np.nan

if "maxspeed" in df.columns:
    df["speed_limit_kmh"] = df["maxspeed"].apply(extract_speed)
else:
    df["speed_limit_kmh"] = np.nan

# --------------------------------
# 4. One-way road detection
# --------------------------------

if "oneway" in df.columns:
    def one_way(value):
        value = str(value).lower()

        if value in ["yes", "true", "1"]:
            return True
        if value in ["no", "false", "0"]:
            return False

        return pd.NA

    df["is_oneway"] = df["oneway"].apply(one_way).astype("boolean")
else:
    df["is_oneway"] = pd.Series(
        pd.NA, index=df.index, dtype="boolean"
    )

# --------------------------------
# 5. Road length calculation
# --------------------------------

if "geometry_wkt" in df.columns:
    geometry = gpd.GeoSeries.from_wkt(
        df["geometry_wkt"], crs="EPSG:4326"
    )
elif "geometry" in df.columns:
    geometry = gpd.GeoSeries.from_wkt(
        df["geometry"], crs="EPSG:4326"
    )
else:
    raise ValueError("Road geometry is missing from CSV.")

roads = gpd.GeoDataFrame(
    df.copy(),
    geometry=geometry,
    crs="EPSG:4326"
)

# Project to UTM zone 43N for metric calculations
metric_roads = roads.to_crs(epsg=32643)

df["road_length_km"] = (
    metric_roads.geometry.length / 1000
).round(4)

# --------------------------------
# 6. Geographic coordinates
# --------------------------------

representative_points = (
    metric_roads.geometry.representative_point()
    .to_crs(epsg=4326)
)

df["latitude"] = representative_points.y
df["longitude"] = representative_points.x

# --------------------------------
# 7. Nearby road density
# --------------------------------

print("Calculating nearby road density...")

spatial_index = metric_roads.sindex

nearby_500 = []
nearby_1000 = []

for index, point in enumerate(
    metric_roads.geometry.representative_point()
):
    if point is None or point.is_empty:
        nearby_500.append(np.nan)
        nearby_1000.append(np.nan)
        continue

    counts = []

    for radius in [500, 1000]:
        candidates = spatial_index.query(point.buffer(radius))

        count = sum(
            1 for candidate in candidates
            if candidate != index
            and metric_roads.geometry.iloc[candidate].distance(point)
            <= radius
        )

        counts.append(count)

    nearby_500.append(counts[0])
    nearby_1000.append(counts[1])

df["nearby_roads_500m"] = nearby_500
df["nearby_roads_1km"] = nearby_1000

# --------------------------------
# 8. Road endpoint connectivity
# --------------------------------

print("Calculating road connectivity...")

endpoint_counts = Counter()

for geom in metric_roads.geometry:
    if geom is None or geom.is_empty:
        continue

    if geom.geom_type == "LineString":
        coords = list(geom.coords)

        if len(coords) >= 2:
            endpoint_counts[tuple(round(v, 1) for v in coords[0])] += 1
            endpoint_counts[tuple(round(v, 1) for v in coords[-1])] += 1

    elif geom.geom_type == "MultiLineString":
        for line in geom.geoms:
            coords = list(line.coords)

            if len(coords) >= 2:
                endpoint_counts[tuple(round(v, 1) for v in coords[0])] += 1
                endpoint_counts[tuple(round(v, 1) for v in coords[-1])] += 1

def get_endpoint_count(geom):
    if geom is None or geom.is_empty:
        return 0

    if geom.geom_type == "LineString":
        coords = list(geom.coords)
    elif geom.geom_type == "MultiLineString":
        coords = [
            coord
            for line in geom.geoms
            for coord in [list(line.coords)[0], list(line.coords)[-1]]
        ]
    else:
        return 0

    return sum(
        endpoint_counts[tuple(round(v, 1) for v in coord)]
        for coord in coords
    )

df["endpoint_connectivity"] = [
    get_endpoint_count(geom)
    for geom in metric_roads.geometry
]

# --------------------------------
# 9. Data quality indicators
# --------------------------------

df["has_road_name"] = (
    df["name"].notna()
    if "name" in df.columns
    else False
)

df["has_speed_limit"] = df["speed_limit_kmh"].notna()
df["has_surface_data"] = df["surface_type"] != "unknown"
df["has_geometry"] = metric_roads.geometry.notna()

# --------------------------------
# 10. Data availability report
# --------------------------------

print("\n========== FEATURE SUMMARY ==========")

print("Total records:", len(df))
print("Total features:", len(df.columns))

print("\nRoad categories:")
print(df["road_category"].value_counts())

print("\nSurface information:")
print(df["surface_type"].value_counts())

print("\nAvailable speed limits:", df["has_speed_limit"].sum())
print("Named roads:", df["has_road_name"].sum())

# Save engineered dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\n========== FEATURE ENGINEERING COMPLETE ==========")
print("Saved file:", OUTPUT_FILE)
print("Final records:", len(df))
print("Final columns:", len(df.columns))