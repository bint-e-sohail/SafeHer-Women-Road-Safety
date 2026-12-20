import os
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

INPUT = os.path.join(
    BASE, "output", "safeher_safety_features.csv"
)

OUTPUT = os.path.join(
    BASE, "output", "safeher_risk_assessment.csv"
)

if not os.path.exists(INPUT):
    raise FileNotFoundError("Safety features file not found!")

df = pd.read_csv(INPUT)

score = pd.Series(0, index=df.index, dtype=int)
evidence = pd.Series(0, index=df.index, dtype=int)

# 1. Road surface condition
if "surface_type" in df.columns:
    surface = df["surface_type"].fillna("").astype(str).str.lower()

    known = ~surface.isin(["", "nan", "none", "unknown"])
    rough = surface.isin([
        "dirt", "ground", "unpaved", "gravel",
        "mud", "sand", "grass"
    ])

    score += rough.astype(int) * 2
    evidence += known.astype(int)

# 2. Road type
if "road_type" in df.columns:
    road = df["road_type"].fillna("").astype(str).str.lower()

    known = ~road.isin(["", "nan", "none", "unknown"])

    score += road.eq("track").astype(int) * 2
    score += road.eq("service").astype(int)
    evidence += known.astype(int)

# 3. Speed limit
if "speed_limit_kmh" in df.columns:
    speed = pd.to_numeric(
        df["speed_limit_kmh"], errors="coerce"
    )

    known = speed.notna() & (speed > 0)

    score += (speed > 50).fillna(False).astype(int)
    score += (speed > 70).fillna(False).astype(int)
    evidence += known.astype(int)

# 4. Distance to police station
# This is an emergency-response accessibility proxy,
# NOT a direct measurement of crime or road safety.
if "nearest_police_km" in df.columns:
    police = pd.to_numeric(
        df["nearest_police_km"], errors="coerce"
    )

    known = police.notna() & (police >= 0)

    score += (police > 5).fillna(False).astype(int)
    score += (police > 10).fillna(False).astype(int)
    evidence += known.astype(int)

# Keep contextual data separate from risk scoring
df["risk_indicator_score"] = score
df["available_evidence_count"] = evidence

df["risk_indicator_level"] = np.select(
    [
        evidence < 2,
        score >= 4,
        score >= 2
    ],
    [
        "Insufficient Data",
        "High",
        "Medium"
    ],
    default="Low"
)

df["risk_indicator_note"] = (
    "Provisional rule-based indicator; not validated AI prediction"
)

df.to_csv(OUTPUT, index=False)

print("\n===== SAFEHER RISK ASSESSMENT =====")
print("Total road records:", len(df))
print("\nIndicator categories:")
print(df["risk_indicator_level"].value_counts())

print("\nSaved successfully:")
print(OUTPUT)