"""Google OR-Tools CVRPTW-P Optimizer (Subprocess-isolated for macOS stability)."""

import json
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import PRIORITY_MAP

INT_SCALE = 100

_WORKER_SCRIPT = r"""
import json, sys, time
import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

data = json.loads(sys.stdin.read())
start_time = time.perf_counter()

num_nodes = data["num_nodes"]
num_vehicles = data["num_vehicles"]
vehicle_capacity = data["vehicle_capacity"]
demands = data["demands"]
ready_times = data["ready_times"]
due_dates = data["due_dates"]
service_times = data["service_times"]
p_levels = data["p_levels"]
cost_matrix = data["cost_matrix"]
transit_time_int = data["transit_time_int"]
w3 = data["w3"]
w4 = data["w4"]
int_scale = data["int_scale"]
time_limit_sec = data["time_limit_sec"]

manager = pywrapcp.RoutingIndexManager(num_nodes, num_vehicles, 0)
routing = pywrapcp.RoutingModel(manager)

def arc_cost_callback(from_index, to_index):
    return int(cost_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)])

transit_cost_idx = routing.RegisterTransitCallback(arc_cost_callback)
routing.SetArcCostEvaluatorOfAllVehicles(transit_cost_idx)

def demand_callback(from_index):
    return demands[manager.IndexToNode(from_index)]

demand_idx = routing.RegisterUnaryTransitCallback(demand_callback)
routing.AddDimensionWithVehicleCapacity(
    demand_idx, 0, [int(vehicle_capacity)] * num_vehicles, True, "Capacity"
)

def time_callback(from_index, to_index):
    fn = manager.IndexToNode(from_index)
    tn = manager.IndexToNode(to_index)
    return int(transit_time_int[fn][tn] + service_times[fn])

time_idx = routing.RegisterTransitCallback(time_callback)
horizon = max(due_dates) * 2 + 300
routing.AddDimension(time_idx, horizon, horizon, False, "Time")
time_dimension = routing.GetDimensionOrDie("Time")

for node_idx in range(num_nodes):
    index = manager.NodeToIndex(node_idx)
    if node_idx == 0:
        time_dimension.CumulVar(index).SetRange(ready_times[0], horizon)
    else:
        time_dimension.CumulVar(index).SetRange(ready_times[node_idx], horizon)
        per_min_penalty = int(round((w3 + w4 * p_levels[node_idx]) * int_scale))
        time_dimension.SetCumulVarSoftUpperBound(index, due_dates[node_idx], per_min_penalty)

for v in range(num_vehicles):
    routing.AddVariableMinimizedByFinalizer(time_dimension.CumulVar(routing.Start(v)))
    routing.AddVariableMinimizedByFinalizer(time_dimension.CumulVar(routing.End(v)))

search_params = pywrapcp.DefaultRoutingSearchParameters()
search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
search_params.time_limit.FromSeconds(int(time_limit_sec))

solution = routing.SolveWithParameters(search_params)
elapsed = time.perf_counter() - start_time

routes = []
if solution:
    for v in range(num_vehicles):
        idx = routing.Start(v)
        route = []
        while not routing.IsEnd(idx):
            route.append(manager.IndexToNode(idx))
            idx = solution.Value(routing.NextVar(idx))
        route.append(manager.IndexToNode(idx))
        if len(route) > 2:
            routes.append(route)

print(json.dumps({"routes": routes, "elapsed": round(elapsed, 4)}))
"""


def solve_cvrptw_p(
    nodes_df: pd.DataFrame,
    dist_matrix: np.ndarray,
    time_matrix: np.ndarray,
    num_vehicles: int,
    vehicle_capacity: int,
    weights: Dict[str, float],
    time_limit_sec: int = 10,
) -> Tuple[List[List[int]], float]:
    """Solve CVRPTW-P via Google OR-Tools in an isolated subprocess."""
    w1 = float(weights.get("w1_distance", 1.0))
    w2 = float(weights.get("w2_time", 1.5))
    w3 = float(weights.get("w3_late_penalty", 5.0))
    w4 = float(weights.get("w4_priority_penalty", 3.0))

    payload = {
        "num_nodes": len(nodes_df),
        "num_vehicles": int(num_vehicles),
        "vehicle_capacity": int(vehicle_capacity),
        "demands": nodes_df["demand"].astype(int).tolist(),
        "ready_times": nodes_df["ready_time"].astype(int).tolist(),
        "due_dates": nodes_df["due_date"].astype(int).tolist(),
        "service_times": nodes_df["service_time"].astype(int).tolist(),
        "p_levels": [PRIORITY_MAP.get(p, 1) for p in nodes_df["priority"].tolist()],
        "cost_matrix": np.round((w1 * dist_matrix + w2 * time_matrix) * INT_SCALE).astype(int).tolist(),
        "transit_time_int": np.round(time_matrix).astype(int).tolist(),
        "w3": w3,
        "w4": w4,
        "int_scale": INT_SCALE,
        "time_limit_sec": int(time_limit_sec),
    }

    proc = subprocess.run(
        [sys.executable, "-c", _WORKER_SCRIPT],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    return out["routes"], float(out["elapsed"])
