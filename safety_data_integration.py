import os
import pandas as pd
import geopandas as gpd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

ROAD_FILE = os.path.join(
    BASE, "output", "safeher_route_features.csv"
)

SAFETY_DIR = os.path.join(
    BASE, "data", "safety_data"
)

OUT_FILE = os.path.join(
    BASE, "output", "safeher_safety_features.csv"
)

roads = pd.read_csv(ROAD_FILE)

if not {"latitude", "longitude"}.issubset(roads.columns):
    raise ValueError("Road latitude/longitude columns missing.")

road_geo = gpd.GeoDataFrame(
    roads.copy(),
    geometry=gpd.points_from_xy(
        roads.longitude, roads.latitude
    ),
    crs="EPSG:4326"
).to_crs("EPSG:32643")

road_xy = np.column_stack([
    road_geo.geometry.x,
    road_geo.geometry.y
])

result = roads.copy()

for col in [
    "nearest_police_km",
    "buildings_500m",
    "buildings_1km",
    "shops_500m",
    "streetlights_100m",
    "cctv_100m"
]:
    result[col] = np.nan


def integrate(filename, distance_col=None, count_cols=None):
    path = os.path.join(SAFETY_DIR, filename)

    if not os.path.exists(path):
        print("Not available:", filename)
        return

    poi = gpd.read_file(path)

    if poi.crs is None:
        print("CRS missing:", filename)
        return

    poi = poi.to_crs("EPSG:32643")
    poi = poi[
        poi.geometry.notna() & ~poi.geometry.is_empty
    ]

    if poi.empty:
        print("No usable records:", filename)
        return

    points = poi.geometry.representative_point()

    xy = np.column_stack([points.x, points.y])

    nearest = []
    counts = {r: [] for r in (count_cols or {})}

    for start in range(0, len(road_xy), 250):
        batch = road_xy[start:start + 250]

        distances = np.sqrt(
            ((batch[:, None, :] - xy[None, :, :]) ** 2)
            .sum(axis=2)
        )

        nearest.extend(distances.min(axis=1))

        for radius in counts:
            counts[radius].extend(
                (distances <= radius).sum(axis=1)
            )

    if distance_col:
        result[distance_col] = np.array(nearest) / 1000

    for radius, column in (count_cols or {}).items():
        result[column] = counts[radius]

    print("Integrated:", filename, len(poi))


os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)

integrate(
    "police_stations.geojson",
    distance_col="nearest_police_km"
)

integrate(
    "buildings.geojson",
    count_cols={
        500: "buildings_500m",
        1000: "buildings_1km"
    }
)

integrate(
    "shops.geojson",
    count_cols={500: "shops_500m"}
)

integrate(
    "streetlights.geojson",
    count_cols={100: "streetlights_100m"}
)

integrate(
    "cctv.geojson",
    count_cols={100: "cctv_100m"}
)

result.to_csv(OUT_FILE, index=False)

print("\nSafety integration completed!")
print("Total road records:", len(result))
print("Saved:", OUT_FILE)