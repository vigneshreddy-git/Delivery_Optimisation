"""Unified evaluation engine for CVRPTW-P solutions and baselines (Section 3.2 & 3.4)."""

from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd

from src.config import PRIORITY_MAP


def evaluate_solution(
    method_name: str,
    routes: List[List[int]],
    nodes_df: pd.DataFrame,
    dist_matrix: np.ndarray,
    time_matrix: np.ndarray,
    vehicle_capacity: int,
    weights: Dict[str, float],
    comp_time_sec: float,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Evaluate any set of vehicle routes under the exact CVRPTW-P objective function."""
    w1 = float(weights.get("w1_distance", 1.0))
    w2 = float(weights.get("w2_time", 1.5))
    w3 = float(weights.get("w3_late_penalty", 5.0))
    w4 = float(weights.get("w4_priority_penalty", 3.0))

    total_distance = 0.0
    total_travel_time = 0.0
    late_deliveries = 0
    high_priority_late = 0
    total_lateness_min = 0.0
    late_penalty_cost = 0.0
    priority_penalty_cost = 0.0
    vehicle_loads = []
    stop_records = []

    for v_idx, route in enumerate(routes, start=1):
        current_time = 0.0
        load = 0

        for seq in range(len(route) - 1):
            u = route[seq]
            v = route[seq + 1]

            leg_dist = float(dist_matrix[u, v])
            leg_time = float(time_matrix[u, v])
            total_distance += leg_dist
            total_travel_time += leg_time
            current_time += leg_time

            if v != 0:
                node = nodes_df.iloc[v]
                ready = float(node["ready_time"])
                due = float(node["due_date"])
                service = float(node["service_time"])
                demand = int(node["demand"])
                priority = str(node["priority"])
                p_level = PRIORITY_MAP.get(priority, 1)

                # Vehicle waits if arriving earlier than customer's ready_time
                service_start = max(current_time, ready)
                lateness = max(0.0, service_start - due)

                if lateness > 0:
                    late_deliveries += 1
                    if priority == "High":
                        high_priority_late += 1
                    total_lateness_min += lateness
                    late_penalty_cost += w3 * lateness
                    priority_penalty_cost += w4 * p_level * lateness

                load += demand
                stop_records.append({
                    "Vehicle": f"V{v_idx}",
                    "Stop_Seq": seq + 1,
                    "Customer_ID": int(node["customer_id"]),
                    "Priority": priority,
                    "Demand": demand,
                    "Ready_Time": int(ready),
                    "Due_Date": int(due),
                    "Arrival_Min": round(service_start, 1),
                    "Lateness_Min": round(lateness, 1),
                    "Status": "Late" if lateness > 0 else "On-Time",
                })

                current_time = service_start + service

        vehicle_loads.append(load)

    total_objective = (
        w1 * total_distance
        + w2 * total_travel_time
        + late_penalty_cost
        + priority_penalty_cost
    )

    avg_util = (
        float(np.mean([min(100.0, (ld / vehicle_capacity) * 100.0) for ld in vehicle_loads]))
        if vehicle_loads and vehicle_capacity > 0
        else 0.0
    )

    summary = {
        "Method": method_name,
        "Objective Cost": round(total_objective, 2),
        "Total Distance (km)": round(total_distance, 2),
        "Travel Time (min)": round(total_travel_time, 2),
        "Late Deliveries": int(late_deliveries),
        "High-Priority Late": int(high_priority_late),
        "Total Lateness (min)": round(total_lateness_min, 1),
        "Vehicles Used": len(routes),
        "Avg Utilization (%)": round(avg_util, 1),
        "Compute Time (s)": round(comp_time_sec, 4),
    }

    stop_df = pd.DataFrame(stop_records)
    return summary, stop_df
