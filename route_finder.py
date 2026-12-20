import os
import math
import networkx as nx
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(
    BASE_DIR, "output", "safeher_road_network.graphml"
)
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "recommended_route.csv")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError("Road network file not found!")

G = nx.read_graphml(INPUT_FILE)

def haversine(lat1, lon1, lat2, lon2):
    radius = 6371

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

    return 2 * radius * math.asin(math.sqrt(a))


def nearest_node(latitude, longitude):
    nearest = None
    min_distance = float("inf")

    for node, data in G.nodes(data=True):
        distance = haversine(
            latitude,
            longitude,
            float(data["latitude"]),
            float(data["longitude"])
        )

        if distance < min_distance:
            min_distance = distance
            nearest = node

    return nearest, min_distance


print("\n===== SAFEHER ROUTE FINDER =====")

start_lat = float(input("Enter starting latitude: "))
start_lon = float(input("Enter starting longitude: "))

end_lat = float(input("Enter destination latitude: "))
end_lon = float(input("Enter destination longitude: "))

start_node, start_gap = nearest_node(start_lat, start_lon)
end_node, end_gap = nearest_node(end_lat, end_lon)

print("\nFinding the shortest route...")

try:
    route = nx.shortest_path(
        G,
        source=start_node,
        target=end_node,
        weight="distance_km"
    )

    route_edges = []
    total_distance = 0

    for u, v in zip(route[:-1], route[1:]):
        edge_data = G.get_edge_data(u, v)
        best_edge = min(
            edge_data.values(),
            key=lambda x: float(x.get("distance_km", 0))
        )

        distance = float(best_edge["distance_km"])
        total_distance += distance

        route_edges.append({
            "start_node": u,
            "end_node": v,
            "latitude": float(G.nodes[v]["latitude"]),
            "longitude": float(G.nodes[v]["longitude"]),
            "road_type": best_edge.get("road_type", "Unknown"),
            "surface": best_edge.get("surface", "Unknown"),
            "distance_km": distance
        })

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pd.DataFrame(route_edges).to_csv(
        OUTPUT_FILE, index=False
    )

    print("\n===== ROUTE FOUND =====")
    print("Route nodes:", len(route))
    print(f"Total road distance: {total_distance:.2f} km")
    print(f"Start snapping distance: {start_gap * 1000:.1f} m")
    print(f"Destination snapping distance: {end_gap * 1000:.1f} m")
    print("Route saved:", OUTPUT_FILE)

except nx.NetworkXNoPath:
    print("No connected route found between these locations.")

except nx.NodeNotFound:
    print("Starting or destination node was not found.")