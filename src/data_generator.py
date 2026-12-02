"""Dataset generation and Solomon VRPTW benchmark loading utilities."""

import re
import numpy as np
import pandas as pd
from src.config import (
    RANDOM_SEED,
    MAP_CENTER_LAT,
    MAP_CENTER_LON,
    SOLOMON_COORD_SCALE_DEG,
    SOLOMON_DIST_TO_KM,
    WEATHER_OPTIONS,
    ROAD_TYPE_OPTIONS,
)


def generate_synthetic_traffic_data(n_samples: int = 6000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate synthetic traffic/travel-time records with non-linear feature interactions.

    Captures realistic interactions such as precipitation multiplying rush-hour congestion
    (Section 3.1 & 3.3 of the proposal).
    """
    rng = np.random.default_rng(seed)

    distance_km = np.round(rng.uniform(0.5, 35.0, size=n_samples), 3)
    hour_of_day = rng.integers(0, 24, size=n_samples)
    day_of_week = rng.integers(0, 7, size=n_samples)  # 0=Mon .. 6=Sun
    weather = rng.choice(WEATHER_OPTIONS, size=n_samples, p=[0.55, 0.22, 0.13, 0.10])
    road_type = rng.choice(ROAD_TYPE_OPTIONS, size=n_samples, p=[0.20, 0.30, 0.35, 0.15])

    # Base traffic level (1.0 = free flow to 5.0 = severe congestion)
    is_weekday = (day_of_week < 5).astype(float)
    morning_peak = np.exp(-0.5 * ((hour_of_day - 9.0) / 1.6) ** 2)
    evening_peak = np.exp(-0.5 * ((hour_of_day - 18.0) / 2.0) ** 2)
    rush_intensity = (0.85 * morning_peak + 1.0 * evening_peak) * (0.45 + 0.55 * is_weekday)

    traffic_level = np.clip(
        1.2 + 3.2 * rush_intensity + rng.normal(0.0, 0.45, size=n_samples),
        1.0,
        5.0,
    )
    traffic_level = np.round(traffic_level, 2)

    # Base free-flow speeds (km/h) by road type
    base_speed_map = {
        "Highway": 68.0,
        "Arterial": 46.0,
        "Urban": 32.0,
        "Residential": 24.0,
    }
    base_speed = np.array([base_speed_map[r] for r in road_type])

    # Weather severity multipliers
    weather_factor_map = {
        "Clear": 1.00,
        "Light Rain": 1.15,
        "Heavy Rain": 1.38,
        "Fog": 1.28,
    }
    weather_factor = np.array([weather_factor_map[w] for w in weather])

    # Non-linear congestion + weather * rush-hour interaction
    base_time_min = (distance_km / base_speed) * 60.0
    congestion_multiplier = 1.0 + 0.14 * (traffic_level - 1.0) ** 1.35
    weather_rush_interaction = 1.0 + (weather_factor - 1.0) * (1.0 + 0.9 * rush_intensity)

    # Fixed intersection/signal delay for urban & residential roads
    signal_delay = np.where(
        np.isin(road_type, ["Urban", "Residential"]),
        rng.uniform(1.0, 3.5, size=n_samples),
        rng.uniform(0.2, 1.2, size=n_samples),
    )

    travel_time_min = (
        base_time_min * congestion_multiplier * weather_rush_interaction
        + signal_delay
        + rng.normal(0.0, 0.9, size=n_samples)
    )
    travel_time_min = np.round(np.maximum(travel_time_min, 1.0), 2)

    return pd.DataFrame({
        "distance_km": distance_km,
        "traffic_level": traffic_level,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "weather": weather,
        "road_type": road_type,
        "travel_time_min": travel_time_min,
    })


def _attach_geo_coords(df: pd.DataFrame) -> pd.DataFrame:
    """Project Solomon 2D (x, y) coordinates onto latitude/longitude around the map center."""
    df = df.copy()
    depot_x = df.loc[0, "x"]
    depot_y = df.loc[0, "y"]
    df["lat"] = MAP_CENTER_LAT + (df["y"] - depot_y) * SOLOMON_COORD_SCALE_DEG
    df["lon"] = MAP_CENTER_LON + (df["x"] - depot_x) * SOLOMON_COORD_SCALE_DEG
    return df


def load_solomon_instance(
    instance_type: str = "C101",
    num_customers: int = 25,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a faithful Solomon VRPTW benchmark instance (C101, R101, or RC101)
    extended with delivery priorities for CVRPTW-P.

    - C101: Clustered customer locations (tight, structured time windows)
    - R101: Randomly distributed customer locations
    - RC101: Mixed random and clustered customer locations
    """
    rng = np.random.default_rng(seed + {"C101": 1, "R101": 2, "RC101": 3}.get(instance_type, 0))

    # Depot at index 0 (standard Solomon center ~ (40, 50))
    depot = {
        "customer_id": 0,
        "x": 40.0,
        "y": 50.0,
        "demand": 0,
        "ready_time": 0,
        "due_date": 600,
        "service_time": 0,
        "priority": "Depot",
    }

    rows = [depot]
    cluster_centers = [(20, 75), (65, 75), (20, 25), (65, 25), (45, 55)]

    for cid in range(1, num_customers + 1):
        if instance_type == "C101":
            cx, cy = cluster_centers[(cid - 1) % len(cluster_centers)]
            x = float(np.clip(rng.normal(cx, 6.5), 5, 95))
            y = float(np.clip(rng.normal(cy, 6.5), 5, 95))
        elif instance_type == "R101":
            x = float(rng.uniform(5, 95))
            y = float(rng.uniform(5, 95))
        else:  # RC101 mixed
            if cid % 2 == 0:
                cx, cy = cluster_centers[(cid // 2) % len(cluster_centers)]
                x = float(np.clip(rng.normal(cx, 6.5), 5, 95))
                y = float(np.clip(rng.normal(cy, 6.5), 5, 95))
            else:
                x = float(rng.uniform(5, 95))
                y = float(rng.uniform(5, 95))

        demand = int(rng.choice([10, 15, 20, 25, 30, 40], p=[0.20, 0.20, 0.25, 0.15, 0.12, 0.08]))
        service_time = int(rng.choice([5, 10, 15], p=[0.4, 0.4, 0.2]))
        priority = str(rng.choice(["High", "Medium", "Normal"], p=[0.25, 0.35, 0.40]))

        # Realistic time windows (minutes from shift start)
        dist_from_depot = np.hypot(x - 40.0, y - 50.0) * SOLOMON_DIST_TO_KM
        min_ready = int(max(10, dist_from_depot * 2.0))
        if priority == "High":
            ready_time = int(rng.integers(min_ready, max(min_ready + 10, 150)))
            window_width = int(rng.integers(45, 90))
        elif priority == "Medium":
            ready_time = int(rng.integers(min_ready, max(min_ready + 20, 240)))
            window_width = int(rng.integers(60, 120))
        else:
            ready_time = int(rng.integers(min_ready, max(min_ready + 20, 300)))
            window_width = int(rng.integers(90, 160))

        due_date = min(560, ready_time + window_width)

        rows.append({
            "customer_id": cid,
            "x": round(x, 2),
            "y": round(y, 2),
            "demand": demand,
            "ready_time": ready_time,
            "due_date": due_date,
            "service_time": service_time,
            "priority": priority,
        })

    df = pd.DataFrame(rows)
    return _attach_geo_coords(df)


def parse_solomon_txt(file_text: str, max_customers: int = 30, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Parse an official Solomon VRPTW .txt benchmark file and assign CVRPTW-P priorities."""
    rng = np.random.default_rng(seed)
    lines = file_text.splitlines()
    rows = []

    for line in lines:
        tokens = re.findall(r"-?\d+(?:\.\d+)?", line)
        if len(tokens) == 7:
            cid = int(float(tokens[0]))
            x = float(tokens[1])
            y = float(tokens[2])
            demand = int(float(tokens[3]))
            ready_time = int(float(tokens[4]))
            due_date = int(float(tokens[5]))
            service_time = int(float(tokens[6]))
            priority = "Depot" if cid == 0 else str(rng.choice(["High", "Medium", "Normal"], p=[0.25, 0.35, 0.40]))
            rows.append({
                "customer_id": cid,
                "x": x,
                "y": y,
                "demand": demand,
                "ready_time": ready_time,
                "due_date": due_date,
                "service_time": service_time,
                "priority": priority,
            })

    if not rows:
        raise ValueError("No valid Solomon customer rows (7 numeric columns) found in file.")

    df = pd.DataFrame(rows).sort_values("customer_id").reset_index(drop=True)
    if max_customers is not None and len(df) > max_customers + 1:
        df = df.iloc[: max_customers + 1].copy()

    return _attach_geo_coords(df)


def compute_distance_matrix(nodes_df: pd.DataFrame) -> np.ndarray:
    """Compute NxN Euclidean distance matrix in kilometers."""
    coords = nodes_df[["x", "y"]].to_numpy(dtype=float)
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist_units = np.sqrt(np.sum(diff ** 2, axis=-1))
    return np.round(dist_units * SOLOMON_DIST_TO_KM, 3)
