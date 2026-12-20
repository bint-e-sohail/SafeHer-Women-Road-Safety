import os
import math
import networkx as nx
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(
    BASE_DIR, "output", "safeher_road_network.graphml"
)
OUTPUT_FILE = os.path.join(
    BASE_DIR, "output", "route_comparison.csv"
)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError("Road network file not found!")

G = nx.read_graphml(INPUT_FILE)

# Approximate planning speeds (km/h), not actual speed limits
SPEEDS = {
    "motorway": 70,
    "trunk": 55,
    "primary": 45,
    "secondary": 35,
    "tertiary": 30,
    "residential": 25,
    "living_street": 15,
    "service": 15,
    "track": 12,
    "unclassified": 25
}

def haversine(lat1, lon1, lat2, lon2):
    r = 6371
    lat1, lon1, lat2, lon2 = map(
        math.radians, [lat1, lon1, lat2, lon2]
    )
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(a))


def nearest_node(lat, lon):
    return min(
        G.nodes,
        key=lambda n: haversine(
            lat, lon,
            float(G.nodes[n]["latitude"]),
            float(G.nodes[n]["longitude"])
        )
    )


# Add estimated travel-time weights
for u, v, key, data in G.edges(keys=True, data=True):
    distance = float(data.get("distance_km", 0))
    road_type = str(data.get("road_type", "unclassified")).lower()
    surface = str(data.get("surface", "unknown")).lower()

    speed = SPEEDS.get(road_type, 20)

    # Conservative planning adjustment for some rough surfaces
    if surface in ["dirt", "ground", "mud", "sand", "unpaved"]:
        speed = min(speed, 15)

    data["estimated_time_min"] = (
        distance / speed * 60 if speed > 0 else float("inf")
    )


print("\n===== SAFEHER ROUTE COMPARISON =====")

start_lat = float(input("Starting latitude: "))
start_lon = float(input("Starting longitude: "))
end_lat = float(input("Destination latitude: "))
end_lon = float(input("Destination longitude: "))

start = nearest_node(start_lat, start_lon)
end = nearest_node(end_lat, end_lon)

results = []

for route_name, weight in [
    ("Shortest", "distance_km"),
    ("Fastest", "estimated_time_min")
]:
    try:
        path = nx.shortest_path(
            G, start, end, weight=weight
        )

        total_distance = 0
        total_time = 0

        for u, v in zip(path[:-1], path[1:]):
            edges = G.get_edge_data(u, v)

            best = min(
                edges.values(),
                key=lambda x: float(x.get(weight, float("inf")))
            )

            total_distance += float(best["distance_km"])
            total_time += float(best["estimated_time_min"])

        for order, node in enumerate(path):
            results.append({
                "route_type": route_name,
                "sequence": order + 1,
                "latitude": float(G.nodes[node]["latitude"]),
                "longitude": float(G.nodes[node]["longitude"]),
                "total_distance_km": round(total_distance, 3),
                "estimated_time_min": round(total_time, 2)
            })

        print(f"\n{route_name} Route")
        print("Distance:", round(total_distance, 2), "km")
        print("Estimated time:", round(total_time, 2), "minutes")

    except nx.NetworkXNoPath:
        print(f"\nNo {route_name.lower()} route available.")

if results:
    pd.DataFrame(results).to_csv(OUTPUT_FILE, index=False)
    print("\nComparison saved:", OUTPUT_FILE)
else:
    print("\nNo routes could be generated.")