import os
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
import folium
from streamlit_folium import st_folium
import streamlit.components.v1 as components
import math
import networkx as nx
from math import radians, sin, cos, sqrt, atan2
from geopy.geocoders import Nominatim
from streamlit_geolocation import streamlit_geolocation


# =========================================================
# 1. PATHS AND PAGE SETTINGS
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

RISK_FILE = os.path.join(OUTPUT_DIR, "safeher_risk_assessment.csv")
ROUTE_FILE = os.path.join(OUTPUT_DIR, "route_comparison.csv")
INCIDENT_FILE = os.path.join(OUTPUT_DIR, "incident_reports.csv")
GRAPH_FILE = os.path.join(
    OUTPUT_DIR,
    "safeher_road_network.graphml"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

st.set_page_config(
    page_title="SafeHer | Smart Safety Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM DESIGN / CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F1F7F5;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #075B56, #087E75);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    color: #075B56;
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 0px;
}

.subtitle {
    color: #526D68;
    font-size: 14px;
    margin-bottom: 22px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #DCEAE5;
    box-shadow: 0 3px 12px rgba(0, 70, 60, 0.07);
    text-align: center;
}

.metric-label {
    color: #526D68;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #075B56;
    font-size: 28px;
    font-weight: 800;
    margin-top: 5px;
}

.section-heading {
    color: #075B56;
    font-size: 21px;
    font-weight: 750;
}

.stButton > button {
    background-color: #087E75;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #075B56;
    color: white;
}

.stTabs [data-baseweb="tab"] {
    color: #075B56;
    font-weight: 650;
}

.stTabs [aria-selected="true"] {
    color: #087E75 !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #DCEAE5;
    border-radius: 10px;
}
/* Main dashboard text */
.stApp,
.stApp p,
.stApp label,
.stApp [data-testid="stMarkdownContainer"] p {
    color: #244640;
}

/* All section headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #075B56 !important;
}

/* Form labels and captions */
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] label,
.stApp .stCaption,
.stApp small {
    color: #244640 !important;
}

/* Input fields */
.stApp input,
.stApp textarea {
    background-color: #FFFFFF !important;
    color: #183B36 !important;
    border: 1px solid #A8C9BF !important;
}

/* Dropdowns */
.stApp [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #183B36 !important;
    border-color: #A8C9BF !important;
}

/* Dropdown options and hover */
[role="option"] {
    background-color: #FFFFFF !important;
    color: #183B36 !important;
}

[role="option"]:hover,
[aria-selected="true"] {
    background-color: #DDF3EA !important;
    color: #075B56 !important;
}

/* Buttons */
.stApp .stButton > button,
.stApp .stFormSubmitButton > button {
    background-color: #087E75 !important;
    color: #FFFFFF !important;
    border: none !important;
}

.stApp .stButton > button:hover,
.stApp .stFormSubmitButton > button:hover {
    background-color: #075B56 !important;
    color: #FFFFFF !important;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #244640 !important;
}

.stTabs [aria-selected="true"] {
    color: #087E75 !important;
}

/* Keep sidebar text white */
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def find_column(dataframe, possible_names):
    """Find a column using possible column-name variations."""
    for name in possible_names:
        if name in dataframe.columns:
            return name

    return None


@st.cache_data(show_spinner=False)
def read_csv_cached(file_path, modified_time):
    return pd.read_csv(file_path)


def load_csv(file_path):
    """Load CSV using cache and file modification time."""

    if os.path.exists(file_path):
        try:
            modified_time = os.path.getmtime(file_path)

            return read_csv_cached(
                file_path,
                modified_time
            )

        except Exception as error:
            st.error(
                f"Could not read {os.path.basename(file_path)}: {error}"
            )

    return pd.DataFrame()


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def clean_number(value, default=0):
    try:
        return float(value)
    except (ValueError, TypeError):
        return default
@st.cache_resource
def load_road_graph():
    if not os.path.exists(GRAPH_FILE):
        return None

    return nx.read_graphml(GRAPH_FILE)


def haversine(lat1, lon1, lat2, lon2):
    radius = 6371

    lat1, lon1, lat2, lon2 = map(
        math.radians,
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return 2 * radius * math.asin(math.sqrt(a))


def nearest_node(graph, latitude, longitude):
    nearest = None
    min_distance = float("inf")

    for node, data in graph.nodes(data=True):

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

# =========================================================
# 4. LOAD MAIN DATA
# =========================================================

df = load_csv(RISK_FILE)

if df.empty:
    st.error(
        "Risk assessment file was not found or is empty. "
        "Please run risk_assessment.py first."
    )
    st.stop()


# Detect important columns
district_col = find_column(
    df,
    ["district", "district_name", "District", "DISTRICT"]
)

latitude_col = find_column(
    df,
    ["latitude", "lat", "Latitude", "LATITUDE"]
)

longitude_col = find_column(
    df,
    ["longitude", "lon", "lng", "Longitude", "LONGITUDE"]
)

risk_col = find_column(
    df,
    ["risk_level", "risk_category", "risk_label",
     "risk_status", "Risk_Level"]
)

road_col = find_column(
    df,
    ["road_type", "highway", "Road_Type"]
)

score_col = find_column(
    df,
    ["risk_indicator_score", "risk_score", "Risk_Score"]
)


# If risk label column is not available, derive it
# from the provisional indicator score.
if risk_col is None and score_col is not None:

    def assign_risk(score):
        if pd.isna(score):
            return "Insufficient Data"

        if score >= 4:
            return "High"
        elif score >= 2:
            return "Medium"
        else:
            return "Low"

    df["dashboard_risk_level"] = df[score_col].apply(assign_risk)
    risk_col = "dashboard_risk_level"


if risk_col is None:
    df["dashboard_risk_level"] = "Insufficient Data"
    risk_col = "dashboard_risk_level"


df[risk_col] = (
    df[risk_col]
    .fillna("Insufficient Data")
    .astype(str)
    .str.strip()
)


# =========================================================
# 5. SIDEBAR
# =========================================================

st.sidebar.markdown("# 🛡️ SafeHer")
st.sidebar.caption("AI-Powered Women’s Road Safety System")
st.sidebar.markdown("---")

st.sidebar.markdown("### Dashboard Filters")

if district_col:
    districts = sorted(
        df[district_col].dropna().astype(str).unique().tolist()
    )

    selected_district = st.sidebar.selectbox(
        "Select District",
        ["All Districts"] + districts
    )

    if selected_district == "All Districts":
        filtered_df = df.copy()
    else:
        filtered_df = df[
            df[district_col].astype(str) == selected_district
        ].copy()

else:
    selected_district = "All Districts"
    filtered_df = df.copy()
    st.sidebar.info("District column was not found in the dataset.")

st.sidebar.markdown("---")
st.sidebar.markdown("### Project Areas")
st.sidebar.write("• Narowal")
st.sidebar.write("• Shakargarh")
st.sidebar.write("• Zafarwal")

st.sidebar.markdown("---")
st.sidebar.caption("SafeHer Project | Road Safety Dashboard")


# =========================================================
# 6. HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🛡️ SafeHer Smart Safety Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Explore road indicators, compare routes and report safety incidents.'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# 7. DASHBOARD METRICS
# =========================================================

total_roads = len(filtered_df)

high_count = (
    filtered_df[risk_col].str.lower() == "high"
).sum()

medium_count = (
    filtered_df[risk_col].str.lower() == "medium"
).sum()

insufficient_count = (
    filtered_df[risk_col].str.lower().isin(
        ["insufficient data", "unknown", "not available"]
    )
).sum()

col1, col2, col3, col4 = st.columns(4)

with col1:
    metric_card("Road Records", f"{total_roads:,}")

with col2:
    metric_card("High Indicators", f"{high_count:,}")

with col3:
    metric_card("Medium Indicators", f"{medium_count:,}")

with col4:
    metric_card("Insufficient Data", f"{insufficient_count:,}")


st.markdown("---")


# =========================================================
# 8. MAIN TABS
# =========================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️ Road Safety Map",
    "📊 Analytics",
    "🧭 Route Comparison",
    "🚨 Incident Reporting & Admin",
    "🆘 Emergency SOS"
])


# =========================================================
# TAB 1: ROAD SAFETY MAP
# =========================================================

with tab1:

    st.markdown(
        '<div class="section-heading">Road Safety Map</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Map markers represent provisional road-risk indicators, "
        "not confirmed dangerous locations."
    )

    if latitude_col and longitude_col:

        map_df = filtered_df.copy()

        map_df[latitude_col] = pd.to_numeric(
            map_df[latitude_col], errors="coerce"
        )

        map_df[longitude_col] = pd.to_numeric(
            map_df[longitude_col], errors="coerce"
        )

        map_df = map_df.dropna(
            subset=[latitude_col, longitude_col]
        )

        if not map_df.empty:

            map_df = map_df.head(1000)

            center_lat = map_df[latitude_col].mean()
            center_lon = map_df[longitude_col].mean()

            safety_map = folium.Map(
                location=[center_lat, center_lon],
                zoom_start=10,
                tiles="CartoDB positron"
            )

            color_map = {
                "high": "red",
                "medium": "orange",
                "low": "green",
                "insufficient data": "gray",
                "unknown": "gray"
            }

            for _, road in map_df.iterrows():

                risk_value = str(road[risk_col]).strip().lower()

                marker_color = color_map.get(
                    risk_value, "gray"
                )

                road_type = (
                    str(road[road_col])
                    if road_col else "Not available"
                )

                popup_text = f"""
                <b>Risk Indicator:</b> {road[risk_col]}<br>
                <b>Road Type:</b> {road_type}
                """

                folium.CircleMarker(
                    location=[
                        road[latitude_col],
                        road[longitude_col]
                    ],
                    radius=4,
                    color=marker_color,
                    fill=True,
                    fill_color=marker_color,
                    fill_opacity=0.75,
                    popup=folium.Popup(
                        popup_text,
                        max_width=250
                    )
                ).add_to(safety_map)

            st_folium(
                safety_map,
                width=None,
                height=520,
                use_container_width=True
            )

            st.markdown("### Map Legend")

            legend1, legend2, legend3, legend4 = st.columns(4)

            with legend1:
                st.markdown("🔴 **High Indicator**")

            with legend2:
                st.markdown("🟠 **Medium Indicator**")

            with legend3:
                st.markdown("🟢 **Low Indicator**")

            with legend4:
                st.markdown("⚪ **Insufficient Data**")

        else:
            st.warning("No valid map coordinates are available.")

    else:
        st.warning(
            "Latitude and longitude columns were not found "
            "in the risk assessment dataset."
        )


# =========================================================
# TAB 2: ANALYTICS
# =========================================================

with tab2:

    st.markdown(
        '<div class="section-heading">Road Safety Analytics</div>',
        unsafe_allow_html=True
    )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        st.markdown("### Risk Indicator Distribution")

        risk_counts = (
            filtered_df[risk_col]
            .value_counts()
            .reset_index()
        )

        risk_counts.columns = ["Risk Level", "Road Count"]

        if not risk_counts.empty:

            fig_risk = px.bar(
                risk_counts,
                x="Risk Level",
                y="Road Count",
                color="Risk Level",
                color_discrete_map={
                    "High": "#D9534F",
                    "Medium": "#E89B36",
                    "Low": "#2E9D70",
                    "Insufficient Data": "#8A9693"
                },
                template="plotly_white"
            )

            fig_risk.update_layout(
                showlegend=False,
                margin=dict(l=10, r=10, t=25, b=10)
            )

            st.plotly_chart(
                fig_risk,
                use_container_width=True
            )

    with chart_col2:

        st.markdown("### Road Type Distribution")

        if road_col:

            road_counts = (
                filtered_df[road_col]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
                .head(10)
                .reset_index()
            )

            road_counts.columns = ["Road Type", "Count"]

            if not road_counts.empty:

                fig_road = px.pie(
                    road_counts,
                    names="Road Type",
                    values="Count",
                    hole=0.45,
                    template="plotly_white"
                )

                fig_road.update_layout(
                    margin=dict(l=10, r=10, t=25, b=10)
                )

                st.plotly_chart(
                    fig_road,
                    use_container_width=True
                )

        else:
            st.info("Road type information is not available.")

    st.markdown("---")

    st.markdown("### Road Data Overview")

    st.dataframe(
        filtered_df.head(100),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# TAB 3: ROUTE COMPARISON
# =========================================================
# =========================================================
# SAFEHER: ROAD NETWORK ROUTE HELPERS
# =========================================================

GRAPH_FILE = os.path.join(
    OUTPUT_DIR,
    "safeher_road_network.graphml"
)


@st.cache_resource
def load_road_graph():
    if not os.path.exists(GRAPH_FILE):
        return None

    return nx.read_graphml(GRAPH_FILE)


@st.cache_data(ttl=86400)
def geocode_place(place_name):

    geolocator = Nominatim(
        user_agent="SafeHer_Women_Road_Safety_App"
    )

    location = geolocator.geocode(
        f"{place_name}, Punjab, Pakistan",
        timeout=10
    )

    if location is None:
        return None

    return (
        float(location.latitude),
        float(location.longitude)
    )


def calculate_distance(lat1, lon1, lat2, lon2):

    earth_radius = 6371

    lat1, lon1, lat2, lon2 = map(
        radians,
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        sin(dlat / 2) ** 2
        + cos(lat1) * cos(lat2)
        * sin(dlon / 2) ** 2
    )

    return 2 * earth_radius * atan2(
        sqrt(a),
        sqrt(1 - a)
    )


def find_nearest_graph_node(graph, latitude, longitude):

    nearest_node = None
    minimum_distance = float("inf")

    for node, data in graph.nodes(data=True):

        node_lat = float(data["latitude"])
        node_lon = float(data["longitude"])

        distance = calculate_distance(
            latitude,
            longitude,
            node_lat,
            node_lon
        )

        if distance < minimum_distance:
            minimum_distance = distance
            nearest_node = node

    return nearest_node, minimum_distance


def calculate_network_route(graph, start_node, end_node):

    path = nx.shortest_path(
        graph,
        source=start_node,
        target=end_node,
        weight="distance_km"
    )

    route_points = []
    total_distance = 0

    for node in path:

        data = graph.nodes[node]

        route_points.append((
            float(data["latitude"]),
            float(data["longitude"])
        ))

    for u, v in zip(path[:-1], path[1:]):

        edge_options = graph.get_edge_data(u, v)

        best_edge = min(
            edge_options.values(),
            key=lambda edge: float(edge["distance_km"])
        )

        total_distance += float(
            best_edge["distance_km"]
        )

    return route_points, total_distance
with tab3:

    st.markdown(
        '<div class="section-heading">Safer Route Comparison</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Compare route distance and estimated travel time. "
        "These estimates are based on the available road network "
        "and planning assumptions."
    )
    # ==============================================
    # GPS + DESTINATION SEARCH
    # ==============================================

    st.markdown("### Find a Route")

    st.caption(
        "Use your current location or enter a starting "
        "place, then search for your destination."
    )

    graph = load_road_graph()

    if graph is None:

        st.warning(
            "Road network not found. Please run "
            "build_road_network.py first."
        )

    else:

        gps_data = streamlit_geolocation()

        gps_available = (
            isinstance(gps_data, dict)
            and gps_data.get("latitude") is not None
            and gps_data.get("longitude") is not None
        )

        if gps_available:

            st.success("GPS location detected.")

            origin_lat = float(gps_data["latitude"])
            origin_lon = float(gps_data["longitude"])

            st.caption(
                f"Current location: "
                f"{origin_lat:.5f}, {origin_lon:.5f}"
            )

        else:

            st.info(
                "GPS location not available. "
                "You can enter your starting place manually."
            )

            origin_lat = None
            origin_lon = None

        manual_origin = st.text_input(
            "Starting Location (optional)",
            placeholder="e.g. Narowal Railway Station"
        )

        destination = st.text_input(
            "Destination",
            placeholder="e.g. Shakargarh Bus Stand"
        )

        if st.button(
            "Find Route",
            use_container_width=True
        ):

            try:

                # Get starting coordinates

                if manual_origin.strip():

                    start_coordinates = geocode_place(
                        manual_origin.strip()
                    )

                elif gps_available:

                    start_coordinates = (
                        origin_lat,
                        origin_lon
                    )

                else:

                    start_coordinates = None

                if not start_coordinates:

                    st.error(
                        "Starting location not found. "
                        "Please enable GPS or enter a valid place."
                    )

                elif not destination.strip():

                    st.error(
                        "Please enter a destination."
                    )

                else:

                    with st.spinner(
                        "Finding destination and calculating route..."
                    ):

                        end_coordinates = geocode_place(
                            destination.strip()
                        )

                    if not end_coordinates:

                        st.error(
                            "Destination not found. "
                            "Please check the place name."
                        )

                    else:

                        start_node, start_gap = (
                            find_nearest_graph_node(
                                graph,
                                start_coordinates[0],
                                start_coordinates[1]
                            )
                        )

                        end_node, end_gap = (
                            find_nearest_graph_node(
                                graph,
                                end_coordinates[0],
                                end_coordinates[1]
                            )
                        )

                        # Reject locations too far from the network

                        if start_gap > 2 or end_gap > 2:

                            st.error(
                                "One or both locations are too far "
                                "from the available SafeHer road network. "
                                "Please select a location inside "
                                "Narowal, Shakargarh or Zafarwal."
                            )

                        else:

                            try:

                                route_points, distance = (
                                    calculate_network_route(
                                        graph,
                                        start_node,
                                        end_node
                                    )
                                )

                                # Assumed average speed: 30 km/h
                                estimated_time = (
                                    distance / 30
                                ) * 60

                                st.success(
                                    "Route calculated successfully!"
                                )

                                col1, col2 = st.columns(2)

                                with col1:

                                    metric_card(
                                        "Route Distance",
                                        f"{distance:.2f} km"
                                    )

                                with col2:

                                    metric_card(
                                        "Estimated Time",
                                        f"{estimated_time:.1f} min"
                                    )

                                st.caption(
                                    "Travel time is estimated using "
                                    "an assumed average speed of "
                                    "30 km/h. It is not live traffic data."
                                )

                                # Display route map

                                center_lat = sum(
                                    p[0] for p in route_points
                                ) / len(route_points)

                                center_lon = sum(
                                    p[1] for p in route_points
                                ) / len(route_points)

                                new_route_map = folium.Map(
                                    location=[
                                        center_lat,
                                        center_lon
                                    ],
                                    zoom_start=12,
                                    tiles="CartoDB positron"
                                )

                                folium.PolyLine(
                                    route_points,
                                    color="#087E75",
                                    weight=6,
                                    opacity=0.9,
                                    tooltip="Recommended Route"
                                ).add_to(new_route_map)

                                folium.Marker(
                                    route_points[0],
                                    tooltip="Start",
                                    icon=folium.Icon(
                                        color="green"
                                    )
                                ).add_to(new_route_map)

                                folium.Marker(
                                    route_points[-1],
                                    tooltip="Destination",
                                    icon=folium.Icon(
                                        color="red"
                                    )
                                ).add_to(new_route_map)

                                st.markdown(
                                    "#### Your Recommended Route"
                                )

                                st_folium(
                                    new_route_map,
                                    width=None,
                                    height=450,
                                    use_container_width=True
                                )

                            except nx.NetworkXNoPath:

                                st.error(
                                    "No connected road route exists "
                                    "between these locations."
                                )

                            except nx.NodeNotFound:

                                st.error(
                                    "Could not connect the selected "
                                    "locations to the road network."
                                )

            except Exception as error:

                st.error(
                    f"Route search error: {error}"
                )

    st.divider()

    route_df = load_csv(ROUTE_FILE)

    if route_df.empty:

        st.warning(
            "Route comparison file is not available. "
            "Please run route_comparison.py first."
        )

    else:

        required_route_columns = [
            "route_type",
            "sequence",
            "latitude",
            "longitude"
        ]

        missing_route_columns = [
            column for column in required_route_columns
            if column not in route_df.columns
        ]

        if missing_route_columns:

            st.error(
                "Route file is missing these columns: "
                + ", ".join(missing_route_columns)
            )

        else:

            route_types = (
                route_df["route_type"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            if route_types:

                selected_route = st.selectbox(
                    "Choose a route",
                    route_types
                )

                selected_data = route_df[
                    route_df["route_type"].astype(str)
                    == selected_route
                ].copy()

                selected_data["latitude"] = pd.to_numeric(
                    selected_data["latitude"],
                    errors="coerce"
                )

                selected_data["longitude"] = pd.to_numeric(
                    selected_data["longitude"],
                    errors="coerce"
                )

                selected_data["sequence"] = pd.to_numeric(
                    selected_data["sequence"],
                    errors="coerce"
                )

                selected_data = selected_data.dropna(
                    subset=[
                        "latitude",
                        "longitude",
                        "sequence"
                    ]
                )

                selected_data = (
                    selected_data
                    .sort_values("sequence")
                    .drop_duplicates(subset=["sequence"])
                )

                if len(selected_data) >= 2:

                    first_row = selected_data.iloc[0]

                    distance = clean_number(
                        first_row.get("total_distance_km", 0)
                    )

                    travel_time = clean_number(
                        first_row.get("estimated_time_min", 0)
                    )

                    route_col1, route_col2 = st.columns(2)

                    with route_col1:
                        metric_card(
                            "Route Distance",
                            f"{distance:.2f} km"
                        )

                    with route_col2:
                        metric_card(
                            "Estimated Time",
                            f"{travel_time:.1f} min"
                        )

                    route_center = [
                        selected_data["latitude"].mean(),
                        selected_data["longitude"].mean()
                    ]

                    route_map = folium.Map(
                        location=route_center,
                        zoom_start=11,
                        tiles="CartoDB positron"
                    )

                    route_points = list(
                        zip(
                            selected_data["latitude"],
                            selected_data["longitude"]
                        )
                    )

                    folium.PolyLine(
                        route_points,
                        color="#087E75",
                        weight=5,
                        opacity=0.85,
                        tooltip=selected_route + " Route"
                    ).add_to(route_map)

                    folium.Marker(
                        route_points[0],
                        tooltip="Route Start",
                        icon=folium.Icon(color="green")
                    ).add_to(route_map)

                    folium.Marker(
                        route_points[-1],
                        tooltip="Route Destination",
                        icon=folium.Icon(color="red")
                    ).add_to(route_map)

                    st.markdown("### Selected Route Map")

                    st_folium(
                        route_map,
                        width=None,
                        height=480,
                        use_container_width=True
                    )

                    with st.expander("View route coordinates"):
                        st.dataframe(
                            selected_data,
                            use_container_width=True,
                            hide_index=True
                        )

                else:
                    st.warning(
                        "This route does not have enough valid "
                        "coordinates to display."
                    )

            else:
                st.warning("No route types were found in the CSV file.")


# =========================================================
# TAB 4: INCIDENT REPORTING AND ADMIN
# =========================================================

with tab4:

    st.markdown(
        '<div class="section-heading">Incident Reporting</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Report a road safety concern or incident. "
        "Reports are stored for admin review."
    )

    # -----------------------------------------------------
    # INCIDENT REPORT FORM
    # -----------------------------------------------------

    with st.form("incident_report_form", clear_on_submit=True):

        st.markdown("### Submit a New Report")

        report_col1, report_col2 = st.columns(2)

        with report_col1:

            report_district = st.selectbox(
                "District",
                ["Narowal", "Shakargarh", "Zafarwal"]
            )

            incident_type = st.selectbox(
                "Incident Type",
                [
                    "Harassment",
                    "Unsafe Road",
                    "Poor Street Lighting",
                    "Suspicious Activity",
                    "Accident",
                    "Other"
                ]
            )

        with report_col2:

            incident_location = st.text_input(
                "Location / Road Name",
                placeholder="Enter road name or nearby landmark"
            )

            incident_date = st.date_input(
                "Incident Date",
                value=datetime.today().date()
            )

        incident_description = st.text_area(
            "Description",
            placeholder="Describe the incident or safety concern..."
        )

        submitted = st.form_submit_button(
            "Submit Incident Report",
            use_container_width=True
        )

        if submitted:

            if not incident_location.strip():
                st.error("Please enter the incident location.")

            elif not incident_description.strip():
                st.error("Please enter a short description.")

            else:

                new_report = {
                    "report_id": (
                        "SH-" + datetime.now().strftime(
                            "%Y%m%d%H%M%S%f"
                        )
                    ),
                    "district": report_district,
                    "incident_type": incident_type,
                    "location": incident_location.strip(),
                    "incident_date": str(incident_date),
                    "description": incident_description.strip(),
                    "timestamp": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "status": "Pending"
                }

                if os.path.exists(INCIDENT_FILE):

                    try:
                        old_reports = pd.read_csv(
                            INCIDENT_FILE,
                            dtype={"report_id": str}
                        )

                    except Exception:
                        old_reports = pd.DataFrame()

                else:
                    old_reports = pd.DataFrame()

                new_report_df = pd.DataFrame([new_report])

                reports_to_save = pd.concat(
                    [old_reports, new_report_df],
                    ignore_index=True
                )

                reports_to_save["report_id"] = (
                    reports_to_save["report_id"].astype(str)
                )

                reports_to_save.to_csv(
                    INCIDENT_FILE,
                    index=False
                )

                st.success(
                    "Your report has been submitted successfully."
                )

                st.info(
                    f"Your Report ID: {new_report['report_id']}"
                )

    st.markdown("---")

    # -----------------------------------------------------
    # ADMIN LOGIN
    # -----------------------------------------------------

    st.markdown("### Admin Verification Panel")

    if "admin_logged_in" not in st.session_state:
        st.session_state["admin_logged_in"] = False

    if not st.session_state["admin_logged_in"]:

        admin_password = st.text_input(
            "Enter Admin Password",
            type="password",
            key="admin_password_input"
        )

        if st.button("Admin Login"):

            if admin_password.strip() == "SafeHer@123":

                st.session_state["admin_logged_in"] = True
                st.success("Admin login successful.")
                st.rerun()

            else:
                st.error("Incorrect password.")

    else:

        st.success("Admin is logged in.")

        if st.button("Logout"):

            st.session_state["admin_logged_in"] = False
            st.rerun()

        # -------------------------------------------------
        # ADMIN REPORT MANAGEMENT
        # -------------------------------------------------

        if os.path.exists(INCIDENT_FILE):

            try:
                reports = pd.read_csv(
                    INCIDENT_FILE,
                    dtype={"report_id": str}
                )

            except Exception as error:
                reports = pd.DataFrame()
                st.error(f"Could not load reports: {error}")

        else:
            reports = pd.DataFrame()

        if reports.empty:

            st.info("No incident reports have been submitted yet.")

        else:

            reports["report_id"] = (
                reports["report_id"].astype(str)
            )

            if "status" not in reports.columns:
                reports["status"] = "Pending"

            reports["status"] = (
                reports["status"].fillna("Pending").astype(str)
            )

            total_reports = len(reports)

            pending_reports = (
                reports["status"].str.lower() == "pending"
            ).sum()

            verified_reports = (
                reports["status"].str.lower() == "verified"
            ).sum()

            rejected_reports = (
                reports["status"].str.lower() == "rejected"
            ).sum()

            admin_col1, admin_col2, admin_col3, admin_col4 = (
                st.columns(4)
            )

            with admin_col1:
                metric_card("Total Reports", total_reports)

            with admin_col2:
                metric_card("Pending", pending_reports)

            with admin_col3:
                metric_card("Verified", verified_reports)

            with admin_col4:
                metric_card("Rejected", rejected_reports)

            st.markdown("### All Incident Reports")

            st.dataframe(
                reports,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Update Report Status")

            report_ids = reports["report_id"].astype(str).tolist()

            selected_report_id = st.selectbox(
                "Select Report ID",
                report_ids
            )

            selected_report = reports[
                reports["report_id"].astype(str)
                == selected_report_id
            ]

            current_status = selected_report.iloc[0]["status"]

            status_options = [
                "Pending",
                "Verified",
                "Rejected"
            ]

            if current_status not in status_options:
                current_status = "Pending"

            new_status = st.selectbox(
                "Set New Status",
                status_options,
                index=status_options.index(current_status)
            )

            if st.button("Update Report Status"):

                reports.loc[
                    reports["report_id"].astype(str)
                    == selected_report_id,
                    "status"
                ] = new_status

                reports["report_id"] = (
                    reports["report_id"].astype(str)
                )

                reports.to_csv(
                    INCIDENT_FILE,
                    index=False
                )

                st.success(
                    f"Report {selected_report_id} updated to {new_status}."
                )

                st.rerun()

# =========================================================
# TAB 5: EMERGENCY SOS
# =========================================================

SOS_FILE = os.path.join(OUTPUT_DIR, "sos_alerts.csv")

with tab5:

    st.markdown(
        '<div class="section-heading">🆘 Emergency SOS Assistance</div>',
        unsafe_allow_html=True
    )

    st.warning(
        "Demo mode: This feature saves an emergency alert locally. "
        "It does not send SMS or contact emergency services."
    )

    st.write(
        "Enter your emergency contact and current location "
        "to create an SOS alert record."
    )

    # -----------------------------------------------------
    # GPS LOCATION
    # -----------------------------------------------------

    st.markdown("### 📍 Current Location")

    st.info(
        "Get your GPS coordinates using the button below. "
        "Then copy them into the SOS form."
    )

    gps_html = """
    <!DOCTYPE html>
    <html>
    <body style="font-family:Arial; background:transparent;">

    <button onclick="getLocation()"
    style="
    background:#087E75;
    color:white;
    border:none;
    padding:12px 18px;
    border-radius:8px;
    font-size:15px;
    cursor:pointer;">
    📍 Get My Current Location
    </button>

    <p id="result" style="font-size:14px;color:green;"></p>

    <script>
    function getLocation() {

        const result = document.getElementById("result");

        if (!navigator.geolocation) {
            result.innerHTML = "GPS is not supported.";
            return;
        }

        result.innerHTML = "Getting your location...";

        navigator.geolocation.getCurrentPosition(
            function(position) {

                const lat = position.coords.latitude.toFixed(6);
                const lon = position.coords.longitude.toFixed(6);

                result.innerHTML =
                    "Latitude: " + lat +
                    "<br>Longitude: " + lon +
                    "<br><br>Copy these values into the SOS form.";

                document.getElementById("lat").value = lat;
                document.getElementById("lon").value = lon;
            },

            function(error) {
                result.innerHTML =
                    "Location unavailable. Allow browser location access.";
            }
        );
    }
    </script>

    <br>
    <label>Latitude</label><br>
    <input id="lat" readonly style="padding:8px;width:90%;">

    <br><br>
    <label>Longitude</label><br>
    <input id="lon" readonly style="padding:8px;width:90%;">

    </body>
    </html>
    """

    components.html(gps_html, height=230)

    st.caption(
        "Copy the GPS values above into the corresponding fields below."
    )

    # -----------------------------------------------------
    # SOS FORM
    # -----------------------------------------------------

    with st.form("sos_emergency_form"):

        st.markdown("### Emergency Details")

        contact_name = st.text_input(
            "Trusted Contact Name",
            placeholder="Enter contact name"
        )

        contact_number = st.text_input(
            "Trusted Contact Phone Number",
            placeholder="e.g. 03XXXXXXXXX"
        )

        emergency_type = st.selectbox(
            "Emergency Type",
            [
                "Feeling Unsafe",
                "Harassment",
                "Road Accident",
                "Medical Emergency",
                "Other"
            ]
        )

        st.markdown("### Enter GPS Coordinates")

        sos_latitude = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=32.1019,
            format="%.6f"
        )

        sos_longitude = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=74.8730,
            format="%.6f"
        )

        emergency_message = st.text_area(
            "Additional Message",
            placeholder="Describe your emergency..."
        )

        confirm_sos = st.checkbox(
            "I confirm that these emergency details are correct."
        )

        sos_submitted = st.form_submit_button(
            "🆘 Create SOS Alert",
            use_container_width=True
        )

        # -------------------------------------------------
        # SAVE SOS ALERT
        # -------------------------------------------------

        if sos_submitted:

            if not contact_name.strip():

                st.error("Please enter your trusted contact name.")

            elif not contact_number.strip():

                st.error("Please enter your trusted contact number.")

            elif not confirm_sos:

                st.error("Please confirm your emergency details.")

            elif not (
                -90 <= sos_latitude <= 90
                and -180 <= sos_longitude <= 180
            ):

                st.error("Please enter valid coordinates.")

            else:

                sos_id = (
                    "SOS-" + datetime.now().strftime("%Y%m%d%H%M%S%f")
                )

                new_sos = {
                    "sos_id": sos_id,
                    "contact_name": contact_name.strip(),
                    "contact_number": contact_number.strip(),
                    "emergency_type": emergency_type,
                    "latitude": sos_latitude,
                    "longitude": sos_longitude,
                    "message": emergency_message.strip(),
                    "created_at": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "status": "Demo Alert - Not Sent"
                }

                if os.path.exists(SOS_FILE):

                    try:
                        old_sos = pd.read_csv(
                            SOS_FILE,
                            dtype={"sos_id": str}
                        )

                    except Exception:
                        old_sos = pd.DataFrame()

                else:
                    old_sos = pd.DataFrame()

                updated_sos = pd.concat(
                    [old_sos, pd.DataFrame([new_sos])],
                    ignore_index=True
                )

                updated_sos["sos_id"] = (
                    updated_sos["sos_id"].astype(str)
                )

                updated_sos.to_csv(
                    SOS_FILE,
                    index=False
                )

                st.success("SOS demo alert record created.")

                st.info(
                    f"Your SOS Reference ID: {sos_id}"
                )

                maps_url = (
                    "https://www.google.com/maps/search/?api=1&query="
                    f"{sos_latitude},{sos_longitude}"
                )

                st.markdown(
                    f"[Open entered location in Google Maps]({maps_url})"
                )

    # -----------------------------------------------------
    # SOS ALERT HISTORY
    # -----------------------------------------------------

    st.markdown("---")

    st.markdown("### SOS Alert History")

    if os.path.exists(SOS_FILE):

        try:
            sos_history = pd.read_csv(
                SOS_FILE,
                dtype={"sos_id": str}
            )

            if not sos_history.empty:

                st.metric(
                    "Total SOS Records",
                    len(sos_history)
                )

                st.dataframe(
                    sos_history,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No SOS records available yet.")

        except Exception as error:

            st.error(f"Could not load SOS history: {error}")

    else:
        st.info("No SOS records available yet.")