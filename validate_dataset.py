import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

print("\n========== SAFEHER DATA VALIDATION ==========\n")

BASE_DIR = Path(__file__).resolve().parent

# Locate engineered dataset
possible_files = [
    BASE_DIR / "output" / "safeher_engineered.csv",
    BASE_DIR / "models" / "output" / "safeher_engineered.csv"
]

INPUT_FILE = next(
    (file for file in possible_files if file.exists()),
    None
)

if INPUT_FILE is None:
    raise FileNotFoundError(
        "safeher_engineered.csv not found. "
        "Check your output folder."
    )

OUTPUT_DIR = INPUT_FILE.parent

# Load data
df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully!")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# --------------------------------
# 1. Duplicate ID analysis
# --------------------------------

print("\n1. Checking duplicate IDs...")

id_column = next(
    (col for col in ["id", "@id", "osm_id"]
     if col in df.columns),
    None
)

if id_column:
    duplicate_ids = df[id_column].duplicated(keep=False)
    print("Repeated ID records:", duplicate_ids.sum())
else:
    duplicate_ids = pd.Series(False, index=df.index)
    print("No ID column found.")

# Do not automatically delete records:
# Some road segments may overlap district boundaries.

# --------------------------------
# 2. Missing value analysis
# --------------------------------

print("\n2. Checking missing values...")

missing = pd.DataFrame({
    "column": df.columns,
    "missing_count": df.isna().sum().values,
    "missing_percent": (
        df.isna().mean().values * 100
    ).round(2)
})

missing = missing.sort_values(
    "missing_percent",
    ascending=False
)

missing.to_csv(
    OUTPUT_DIR / "feature_missingness.csv",
    index=False
)

# --------------------------------
# 3. Coordinate validation
# --------------------------------

print("\n3. Checking coordinates...")

if {"latitude", "longitude"}.issubset(df.columns):

    df["coordinate_valid"] = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
        & df["latitude"].notna()
        & df["longitude"].notna()
    )

    print(
        "Valid coordinates:",
        df["coordinate_valid"].sum()
    )

    print(
        "Invalid coordinates:",
        (~df["coordinate_valid"]).sum()
    )

else:
    df["coordinate_valid"] = False
    print("Coordinate columns are unavailable.")

# --------------------------------
# 4. Road length validation
# --------------------------------

print("\n4. Checking road lengths...")

if "road_length_km" in df.columns:

    df["road_length_valid"] = (
        df["road_length_km"].notna()
        & (df["road_length_km"] > 0)
    )

    print(
        "Valid road lengths:",
        df["road_length_valid"].sum()
    )

else:
    df["road_length_valid"] = False

# --------------------------------
# 5. Safety data availability
# --------------------------------

print("\n5. Checking safety feature availability...")

safety_features = [
    "lighting",
    "distance_to_police_km",
    "houses_nearby",
    "cctv",
    "shops_open",
    "previous_incident",
    "mobile_network",
    "is_night"
]

availability = []

for feature in safety_features:

    if feature in df.columns:
        available = df[feature].notna().sum()
        status = "Present"
    else:
        available = 0
        status = "Not available"

    availability.append({
        "feature": feature,
        "available_records": available,
        "status": status
    })

availability_df = pd.DataFrame(availability)

availability_df.to_csv(
    OUTPUT_DIR / "safety_feature_availability.csv",
    index=False
)

print(availability_df.to_string(index=False))

# --------------------------------
# 6. District-wise analysis
# --------------------------------

print("\n6. District-wise record analysis...")

if "district" in df.columns:
    district_report = (
        df.groupby("district")
        .size()
        .reset_index(name="road_records")
    )

    district_report.to_csv(
        OUTPUT_DIR / "district_validation.csv",
        index=False
    )

    print(district_report.to_string(index=False))

# --------------------------------
# 7. Save validated dataset
# --------------------------------

OUTPUT_FILE = OUTPUT_DIR / "safeher_validated.csv"

df.to_csv(OUTPUT_FILE, index=False)

# --------------------------------
# 8. Generate text report
# --------------------------------

report_path = OUTPUT_DIR / "validation_report.txt"

with open(report_path, "w", encoding="utf-8") as report:

    report.write("SAFEHER DATA VALIDATION REPORT\n")
    report.write("=" * 40 + "\n")
    report.write(
        f"Generated: {datetime.now()}\n\n"
    )

    report.write(f"Total records: {len(df)}\n")
    report.write(f"Total columns: {len(df.columns)}\n")

    report.write(
        f"Duplicate ID records: {duplicate_ids.sum()}\n\n"
    )

    report.write("MISSING VALUE SUMMARY\n")
    report.write(missing.to_string(index=False))

    report.write("\n\nSAFETY FEATURE AVAILABILITY\n")
    report.write(availability_df.to_string(index=False))

print("\n========== VALIDATION COMPLETE ==========")
print("Validated dataset:", OUTPUT_FILE)
print("Missing values report: feature_missingness.csv")
print("Safety availability: safety_feature_availability.csv")
print("District report: district_validation.csv")
print("Full report: validation_report.txt")