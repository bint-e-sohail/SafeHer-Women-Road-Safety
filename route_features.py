import pandas as pd
import os

# Project output folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

INPUT_FILE = os.path.join(OUTPUT_DIR, "safeher_validated.csv")
ENGINEERED_FILE = os.path.join(OUTPUT_DIR, "safeher_engineered.csv")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "safeher_route_features.csv")

# Read available dataset
if os.path.exists(INPUT_FILE):
    df = pd.read_csv(INPUT_FILE)
elif os.path.exists(ENGINEERED_FILE):
    df = pd.read_csv(ENGINEERED_FILE)
else:
    raise FileNotFoundError("Validated or engineered CSV not found in output folder.")

print("Dataset loaded:", len(df), "roads")

# 1. Road distance
if "road_length_km" in df.columns:
    df["route_distance_km"] = pd.to_numeric(
        df["road_length_km"], errors="coerce"
    )
else:
    df["route_distance_km"] = pd.NA

# 2. Road type
if "road_type" not in df.columns:
    if "highway" in df.columns:
        df["road_type"] = df["highway"]
    else:
        df["road_type"] = "Unknown"

df["road_type"] = df["road_type"].fillna("Unknown")

# 3. Surface information
if "surface_type" not in df.columns:
    if "surface" in df.columns:
        df["surface_type"] = df["surface"]
    else:
        df["surface_type"] = "Unknown"

df["surface_type"] = df["surface_type"].fillna("Unknown")

# 4. Speed information
if "speed_limit_kmh" not in df.columns:
    df["speed_limit_kmh"] = pd.NA

df["speed_limit_kmh"] = pd.to_numeric(
    df["speed_limit_kmh"], errors="coerce"
)

# Estimated speeds for missing speed-limit records.
# These are planning assumptions, NOT actual speed limits.
estimated_speeds = {
    "motorway": 80,
    "trunk": 60,
    "primary": 50,
    "secondary": 40,
    "tertiary": 35,
    "residential": 25,
    "living_street": 15,
    "service": 15,
    "track": 15,
    "unclassified": 25
}

def get_speed(row):
    actual = row["speed_limit_kmh"]

    if pd.notna(actual) and actual > 0:
        return actual, "OSM speed limit"

    road = str(row["road_type"]).lower()
    estimated = estimated_speeds.get(road)

    if estimated is not None:
        return estimated, "Estimated planning speed"

    return pd.NA, "Unknown"

speed_results = df.apply(get_speed, axis=1)

df["planning_speed_kmh"] = [
    item[0] for item in speed_results
]

df["speed_source"] = [
    item[1] for item in speed_results
]

# 5. Estimated travel time
df["estimated_travel_time_min"] = (
    df["route_distance_km"] /
    pd.to_numeric(df["planning_speed_kmh"], errors="coerce")
) * 60

# 6. One-way road information
if "is_oneway" not in df.columns:
    df["is_oneway"] = "Unknown"

df["oneway_status"] = df["is_oneway"].fillna("Unknown")

# 7. Connectivity information
for col in ["nearby_roads_500m", "nearby_roads_1km",
            "endpoint_connectivity"]:
    if col not in df.columns:
        df[col] = pd.NA

# 8. Surface-based travel difficulty indicator
def surface_difficulty(surface):
    surface = str(surface).lower()

    if surface in ["asphalt", "paved", "concrete"]:
        return "Lower"

    if surface in ["gravel", "unpaved", "dirt", "ground"]:
        return "Higher"

    return "Unknown"

df["surface_travel_difficulty"] = (
    df["surface_type"].apply(surface_difficulty)
)

# 9. Data availability flags
df["has_distance"] = df["route_distance_km"].notna()
df["has_speed_information"] = df["planning_speed_kmh"].notna()
df["has_surface_information"] = (
    df["surface_type"].astype(str).str.lower() != "unknown"
)

# Save output
df.to_csv(OUTPUT_FILE, index=False)

print("\nRoute feature engineering completed!")
print("Total roads:", len(df))
print("Output:", OUTPUT_FILE)

print("\nRoad type distribution:")
print(df["road_type"].value_counts().head(10))

print("\nSpeed information:")
print(df["speed_source"].value_counts())

print("\nFile saved successfully!")