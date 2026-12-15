"""Central configuration, hazard definitions, neighborhood geometry, and crew specs."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
RANDOM_SEED = 42

IMAGE_SIZE = 64

HAZARD_CLASSES: list[str] = [
    "pothole_roadway",
    "water_main_leak",
    "streetlight_outage",
    "fallen_tree_obstruction",
]

HAZARD_LABELS: dict[str, str] = {
    "pothole_roadway": "Pothole / Roadway Cavity",
    "water_main_leak": "Water Main / Flooding",
    "streetlight_outage": "Streetlight / Signal Outage",
    "fallen_tree_obstruction": "Fallen Tree / Obstruction",
}

HAZARD_COLORS_RGB: dict[str, list[int]] = {
    "pothole_roadway": [245, 158, 11],       # Amber
    "water_main_leak": [56, 189, 248],       # Cyan
    "streetlight_outage": [168, 85, 247],    # Purple
    "fallen_tree_obstruction": [239, 68, 68] # Red
}

# Estimated field repair duration (minutes) and SLA window (hours) by hazard type
REPAIR_DURATION_MINS: dict[str, int] = {
    "pothole_roadway": 45,
    "water_main_leak": 95,
    "streetlight_outage": 35,
    "fallen_tree_obstruction": 75,
}

# Realistic metro dispatch grid (modeled on Seattle-area central corridors)
CITY_CENTER = (47.6062, -122.3321)

NEIGHBORHOOD_ZONES: dict[str, dict] = {
    "downtown_core": {"lat": 47.6080, "lon": -122.3350, "arterial_weight": 1.35},
    "capitol_hill": {"lat": 47.6253, "lon": -122.3222, "arterial_weight": 1.15},
    "south_lake_union": {"lat": 47.6245, "lon": -122.3380, "arterial_weight": 1.25},
    "ballard_corridor": {"lat": 47.6677, "lon": -122.3820, "arterial_weight": 1.00},
    "beacon_hill": {"lat": 47.5790, "lon": -122.3115, "arterial_weight": 0.95},
    "university_district": {"lat": 47.6615, "lon": -122.3130, "arterial_weight": 1.20},
    "sodo_industrial": {"lat": 47.5810, "lon": -122.3340, "arterial_weight": 1.30},
}

CREW_DEPOTS: list[dict] = [
    {"crew_id": "CREW_NORTH", "name": "North District Unit", "lat": 47.6520, "lon": -122.3350, "color": [34, 211, 238]},
    {"crew_id": "CREW_CENTRAL", "name": "Central Rapid Response", "lat": 47.6062, "lon": -122.3321, "color": [250, 204, 21]},
    {"crew_id": "CREW_SOUTH", "name": "South Arterial Unit", "lat": 47.5805, "lon": -122.3250, "color": [74, 222, 128]},
]
