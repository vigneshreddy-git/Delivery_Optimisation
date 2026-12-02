"""Configuration constants and defaults for the CVRPTW-P system."""

RANDOM_SEED = 42

# DNN Training Hyperparameters (Section 3.1)
DNN_EPOCHS = 80
DNN_BATCH_SIZE = 64
DNN_LEARNING_RATE = 0.001
DNN_PATIENCE = 10

# Default Combined Objective Weights (Section 3.2)
# Total Cost = sum(w1*d_ij + w2*t_ij)*x_ijk + sum(w3*LatePenalty_j + w4*PriorityPenalty_j)
DEFAULT_WEIGHTS = {
    "w1_distance": 1.0,
    "w2_time": 1.5,
    "w3_late_penalty": 5.0,
    "w4_priority_penalty": 3.0,
}

# Priority Levels & Multipliers
PRIORITY_MAP = {
    "Normal": 1,
    "Medium": 2,
    "High": 3,
}

PRIORITY_COLORS = {
    "High": "red",
    "Medium": "orange",
    "Normal": "blue",
}

# Vehicle route colors for Folium & Plotly
VEHICLE_COLORS = [
    "#1f77b4", "#e63946", "#2a9d8f", "#f4a261", "#8338ec",
    "#ff006e", "#3a86ff", "#fb5607", "#06d6a0", "#118ab2",
    "#6d597a", "#b56576", "#355070", "#588157", "#bc6c25",
]

# Geographic projection center (Greater Noida / NCR) to map Solomon 2D coordinates onto Folium
MAP_CENTER_LAT = 28.4744
MAP_CENTER_LON = 77.5040
SOLOMON_COORD_SCALE_DEG = 0.0022  # ~0.24 km per Solomon unit
SOLOMON_DIST_TO_KM = 0.35         # Scale Solomon Euclidean units to realistic urban km

WEATHER_OPTIONS = ["Clear", "Light Rain", "Heavy Rain", "Fog"]
ROAD_TYPE_OPTIONS = ["Highway", "Arterial", "Urban", "Residential"]
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
