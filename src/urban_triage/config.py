"""Central configuration, hazard definitions, Bengaluru road corridors, and crew depots."""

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
    "pothole_roadway": "Carriageway Pothole",
    "water_main_leak": "Waterlogging / Main Leak",
    "streetlight_outage": "Streetlight / Signal Fault",
    "fallen_tree_obstruction": "Fallen Tree / Obstruction",
}

HAZARD_COLORS_RGB: dict[str, list[int]] = {
    "pothole_roadway": [217, 119, 6],
    "water_main_leak": [14, 165, 233],
    "streetlight_outage": [139, 92, 246],
    "fallen_tree_obstruction": [225, 29, 72],
}

# Estimated field repair duration (minutes) by hazard type
REPAIR_DURATION_MINS: dict[str, int] = {
    "pothole_roadway": 45,
    "water_main_leak": 95,
    "streetlight_outage": 35,
    "fallen_tree_obstruction": 75,
}

# Bengaluru metropolitan road network corridors
CITY_CENTER = (12.9716, 77.5946)

NEIGHBORHOOD_ZONES: dict[str, dict] = {
    "indiranagar_100ft": {"lat": 12.9784, "lon": 77.6408, "arterial_weight": 1.30},
    "koramangala_sony": {"lat": 12.9352, "lon": 77.6245, "arterial_weight": 1.35},
    "silk_board_junction": {"lat": 12.9177, "lon": 77.6238, "arterial_weight": 1.50},
    "bellandur_orr": {"lat": 12.9279, "lon": 77.6762, "arterial_weight": 1.45},
    "whitefield_itpl": {"lat": 12.9698, "lon": 77.7500, "arterial_weight": 1.25},
    "hebbal_flyover": {"lat": 13.0358, "lon": 77.5970, "arterial_weight": 1.40},
    "jayanagar_4th": {"lat": 12.9250, "lon": 77.5938, "arterial_weight": 1.10},
}

CREW_DEPOTS: list[dict] = [
    {"crew_id": "WARD_EAST_01", "name": "East Zone Depot (Indiranagar)", "lat": 12.9780, "lon": 77.6420, "color": [56, 189, 248]},
    {"crew_id": "WARD_SOUTH_02", "name": "South Arterial Unit (Silk Board)", "lat": 12.9185, "lon": 77.6230, "color": [245, 158, 11]},
    {"crew_id": "WARD_NORTH_03", "name": "North Corridor Unit (Hebbal)", "lat": 13.0320, "lon": 77.5950, "color": [52, 211, 153]},
]
