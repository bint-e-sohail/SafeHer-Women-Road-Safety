import os
import geopandas as gpd
import networkx as nx
from pyproj import Geod
from shapely.geometry import LineString, MultiLineString

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

INPUT_FILE = os.path.join(OUTPUT_DIR, "safeher_roads.geojson")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "safeher_road_network.graphml")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        "safeher_roads.geojson not found in output folder."
    )

roads = gpd.read_file(INPUT_FILE)

if roads.crs is None:
    raise ValueError("Road GeoJSON has no CRS information.")

roads = roads.to_crs("EPSG:4326")

geod = Geod(ellps="WGS84")
G = nx.MultiDiGraph()

def node_id(point):
    return f"{point[0]:.6f}_{point[1]:.6f}"

def is_oneway(value):
    value = str(value).strip().lower()
    return value in ["yes", "true", "1", "-1"]

def add_line_to_graph(line, properties):
    coords = list(line.coords)

    if len(coords) < 2:
        return

    oneway = str(properties.get("oneway", "")).lower()

    # OSM -1 means travel direction is opposite to geometry direction
    if oneway == "-1":
        coords = coords[::-1]

    for i in range(len(coords) - 1):
        start = coords[i]
        end = coords[i + 1]

        if start == end:
            continue

        start_id = node_id(start)
        end_id = node_id(end)

        _, _, distance = geod.inv(
            start[0], start[1],
            end[0], end[1]
        )

        if distance <= 0:
            continue

        common_data = {
            "distance_km": float(distance / 1000),
            "road_type": str(properties.get("highway", "Unknown")),
            "surface": str(properties.get("surface", "Unknown")),
            "name": str(properties.get("name", "Unknown")),
        }

        G.add_node(
            start_id,
            latitude=float(start[1]),
            longitude=float(start[0])
        )

        G.add_node(
            end_id,
            latitude=float(end[1]),
            longitude=float(end[0])
        )

        # Preserve one-way direction
        G.add_edge(start_id, end_id, **common_data)

        # Add reverse direction only for two-way roads
        if oneway not in ["yes", "true", "1", "-1"]:
            G.add_edge(end_id, start_id, **common_data)

for _, row in roads.iterrows():
    geometry = row.geometry

    if geometry is None or geometry.is_empty:
        continue

    properties = row.drop(labels=["geometry"]).to_dict()

    if isinstance(geometry, LineString):
        add_line_to_graph(geometry, properties)

    elif isinstance(geometry, MultiLineString):
        for part in geometry.geoms:
            add_line_to_graph(part, properties)

    else:
        continue

# Save graph
nx.write_graphml(G, OUTPUT_FILE)

print("\nSafeHer road network created!")
print("Road records:", len(roads))
print("Graph nodes:", G.number_of_nodes())
print("Graph edges:", G.number_of_edges())
print("Connected components:",
      nx.number_weakly_connected_components(G))
print("Saved at:", OUTPUT_FILE)