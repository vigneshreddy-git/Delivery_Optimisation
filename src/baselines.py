"""Classical baseline routing algorithms for benchmarking (Section 2.1 & 3.4):
1. Nearest Neighbor (Capacity-aware)
2. Clarke-Wright Savings Algorithm (Capacity-aware)
"""

import time
from typing import List, Tuple

import numpy as np
import pandas as pd


def solve_nearest_neighbor(
    nodes_df: pd.DataFrame,
    dist_matrix: np.ndarray,
    num_vehicles: int,
    vehicle_capacity: int,
) -> Tuple[List[List[int]], float]:
    """Constructive Nearest Neighbor baseline respecting vehicle capacity."""
    start_time = time.perf_counter()

    demands = nodes_df["demand"].astype(int).tolist()
    unvisited = set(range(1, len(nodes_df)))
    routes: List[List[int]] = []

    for _ in range(num_vehicles):
        if not unvisited:
            break
        route = [0]
        load = 0
        current = 0

        while True:
            feasible = [c for c in unvisited if load + demands[c] <= vehicle_capacity]
            if not feasible:
                break
            nearest = min(feasible, key=lambda c: dist_matrix[current, c])
            route.append(nearest)
            load += demands[nearest]
            unvisited.remove(nearest)
            current = nearest

        route.append(0)
        if len(route) > 2:
            routes.append(route)

    # If any customers remain due to strict fleet limit, append to least-loaded vehicle
    for c in sorted(unvisited):
        if not routes:
            routes.append([0, c, 0])
        else:
            best_r = min(routes, key=lambda r: sum(demands[n] for n in r))
            best_r.insert(-1, c)

    elapsed = time.perf_counter() - start_time
    return routes, round(elapsed, 4)


def solve_clarke_wright(
    nodes_df: pd.DataFrame,
    dist_matrix: np.ndarray,
    num_vehicles: int,
    vehicle_capacity: int,
) -> Tuple[List[List[int]], float]:
    """Parallel Clarke-Wright Savings algorithm respecting vehicle capacity."""
    start_time = time.perf_counter()

    n = len(nodes_df)
    demands = nodes_df["demand"].astype(int).tolist()

    # Start with one dedicated route [0, i, 0] per customer
    routes = {i: [i] for i in range(1, n)}
    route_load = {i: demands[i] for i in range(1, n)}
    cust_to_route = {i: i for i in range(1, n)}

    # Compute savings s_ij = d(0, i) + d(0, j) - d(i, j)
    savings = []
    for i in range(1, n):
        for j in range(i + 1, n):
            s = dist_matrix[0, i] + dist_matrix[0, j] - dist_matrix[i, j]
            savings.append((s, i, j))
    savings.sort(key=lambda x: x[0], reverse=True)

    for _, i, j in savings:
        ri = cust_to_route[i]
        rj = cust_to_route[j]
        if ri == rj:
            continue

        route_i = routes[ri]
        route_j = routes[rj]

        # Only merge if i and j are exterior (start/end) nodes of their routes
        i_is_end = route_i[-1] == i
        i_is_start = route_i[0] == i
        j_is_start = route_j[0] == j
        j_is_end = route_j[-1] == j

        if not ((i_is_end or i_is_start) and (j_is_start or j_is_end)):
            continue

        if route_load[ri] + route_load[rj] > vehicle_capacity:
            continue

        # Orient routes so i connects directly to j
        if i_is_start:
            route_i = route_i[::-1]
        if j_is_end:
            route_j = route_j[::-1]

        merged = route_i + route_j
        routes[ri] = merged
        route_load[ri] += route_load[rj]
        for node in route_j:
            cust_to_route[node] = ri
        del routes[rj]
        del route_load[rj]

    # If more routes than available vehicles, merge smallest routes together
    final_inner = list(routes.values())
    while len(final_inner) > num_vehicles:
        final_inner.sort(key=lambda r: sum(demands[c] for c in r))
        r1 = final_inner.pop(0)
        r2 = final_inner.pop(0)
        final_inner.append(r1 + r2)

    formatted_routes = [[0] + r + [0] for r in final_inner]
    elapsed = time.perf_counter() - start_time
    return formatted_routes, round(elapsed, 4)
