"""
Configuration File

This file stores all the global constants and configuration settings for the 
railway simulation. This includes:
- Physical constants (EARTH_RADIUS)
- OSM parsing tags
- Default properties for tracks
- Detailed definitions for all train types
"""

from enum import Enum

# --- Physical Constants ---
EARTH_RADIUS = 6371  # Earth radius in kilometers

# --- OSM Parser Configuration ---
NODE_RAILWAY_TAGS = {'station', 'halt', 'junction', 'razed', 'yard', 'depot'}
EDGE_RAILWAY_TAGS = {'rail', 'light_rail', 'tram', 'subway', 'narrow_gauge'}

# Default properties for tracks if OSM data is missing tags
DEFAULT_EDGE_PROPS = {
    "maxspeed": 60, 
    "gauge": "broad", 
    "electrified": "no",
    "tracks": 1, 
    "usage": "branch"
}

# --- Train Type Definitions ---
# This dictionary defines the parameters for each category of train.
# - priority: Lower number is higher priority (0 is highest)
# - speed_kmph: Average cruising speed
# - stop_behavior: 'major' (only major stations), 'mixed' (some major), 'all' (all stations)
# - min/max_dist_km: Used by the scheduler to find appropriate routes
# - capacity: Passenger/cargo capacity
# - operating_hours: (start, end) hour of the day when trains can start
TRAIN_TYPES = {
    "rajdhani": {"display": "Rajdhani Express", "priority": 1, "speed_kmph": 130, "stop_behavior": "major", "color": "#ff4d4d", "min_dist_km": 800, "max_dist_km": 3000, "headway_minutes": 180, "capacity": 400, "operating_hours": (6, 23), "maintenance_window": (2, 5)},
    "duronto": {"display": "Duronto Express", "priority": 2, "speed_kmph": 125, "stop_behavior": "major", "color": "#ffff4d", "min_dist_km": 700, "max_dist_km": 2500, "headway_minutes": 240, "capacity": 350, "operating_hours": (5, 24), "maintenance_window": (1, 4)},
    "shatabdi": {"display": "Shatabdi Express", "priority": 2, "speed_kmph": 130, "stop_behavior": "major", "color": "#4dffff", "min_dist_km": 200, "max_dist_km": 800, "headway_minutes": 120, "capacity": 300, "operating_hours": (6, 22), "maintenance_window": (23, 5)},
    "vande_bharat": {"display": "Vande Bharat (VBA)", "priority": 2, "speed_kmph": 140, "stop_behavior": "major", "color": "#ffffff", "min_dist_km": 200, "max_dist_km": 900, "headway_minutes": 90, "capacity": 280, "operating_hours": (6, 22), "maintenance_window": (23, 5)},
    "mail_express": {"display": "Mail & Express", "priority": 3, "speed_kmph": 110, "stop_behavior": "mixed", "color": "#ff944d", "min_dist_km": 250, "max_dist_km": 1500, "headway_minutes": 60, "capacity": 500, "operating_hours": (0, 24), "maintenance_window": (2, 4)},
    "passenger_nonexpress": {"display": "Passenger (non-express)", "priority": 4, "speed_kmph": 80, "stop_behavior": "all", "color": "#4d94ff", "min_dist_km": 50, "max_dist_km": 400, "headway_minutes": 30, "capacity": 600, "operating_hours": (5, 23), "maintenance_window": (0, 4)},
    "suburban_local": {"display": "Suburban / EMU locals", "priority": 4, "speed_kmph": 70, "stop_behavior": "all", "color": "#b3b3b3", "min_dist_km": 10, "max_dist_km": 150, "headway_minutes": 15, "capacity": 800, "operating_hours": (4, 24), "maintenance_window": (1, 3)},
    "freight_goods": {"display": "Freight / Goods", "priority": 5, "speed_kmph": 75, "stop_behavior": "major", "color": "#a64dff", "min_dist_km": 300, "max_dist_km": 2000, "headway_minutes": 360, "capacity": 2000, "operating_hours": (22, 6), "maintenance_window": (6, 8)},
    "parcel_container": {"display": "Parcel / Container Express", "priority": 4, "speed_kmph": 90, "stop_behavior": "major", "color": "#4da6ff", "min_dist_km": 400, "max_dist_km": 2200, "headway_minutes": 240, "capacity": 1000, "operating_hours": (20, 8), "maintenance_window": (8, 10)},
    "special_trains": {"display": "Special / Festival Trains", "priority": 3, "speed_kmph": 100, "stop_behavior": "mixed", "color": "#ff4da6", "min_dist_km": 200, "max_dist_km": 1800, "headway_minutes": 480, "capacity": 450, "operating_hours": (0, 24), "maintenance_window": (2, 5)}
}

# --- Simulation Component Enums ---

class WeatherTypes(Enum):
    """Enumeration for weather conditions."""
    CLEAR = "clear"
    RAIN = "rain"
    FOG = "fog"
    STORM = "storm"
    HEAT_WAVE = "heat_wave"
    CYCLONE = "cyclone"
