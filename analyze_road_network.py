import os
import networkx as nx

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(
    BASE_DIR, "output", "safeher_road_network.graphml"
)
OUTPUT_FILE = os.path.join(
    BASE_DIR, "output", "network_report.txt"
)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError("Road network GraphML file not found!")

G = nx.read_graphml(INPUT_FILE)

total_nodes = G.number_of_nodes()
total_edges = G.number_of_edges()

components = list(nx.weakly_connected_components(G))
largest_component = max(components, key=len) if components else set()

isolated_nodes = list(nx.isolates(G))

report = f"""
SAFEHER ROAD NETWORK ANALYSIS
=============================

Total Nodes: {total_nodes}
Total Directed Edges: {total_edges}

Weakly Connected Components: {len(components)}

Largest Connected Component:
{len(largest_component)} nodes

Largest Component Coverage:
{(len(largest_component) / total_nodes * 100) if total_nodes else 0:.2f}%

Isolated Nodes: {len(isolated_nodes)}

Network Status:
{"Ready for initial route testing" if total_nodes > 0 and total_edges > 0 else "Network needs checking"}
"""

print(report)

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    file.write(report)

print("Report saved at:", OUTPUT_FILE)