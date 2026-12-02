"""CLI pipeline: generate data, train the 128-64-32 DNN, save artifacts, and run benchmark."""

import os
import pandas as pd

from src.config import DEFAULT_WEIGHTS
from src.data_generator import (
    generate_synthetic_traffic_data,
    load_solomon_instance,
    compute_distance_matrix,
)
from src.optimizer import solve_cvrptw_p
from src.dnn_model import TravelTimePredictor
from src.baselines import solve_nearest_neighbor, solve_clarke_wright
from src.evaluator import evaluate_solution


def main():
    print("=" * 65)
    print("AI-BASED INTELLIGENT DELIVERY ROUTE OPTIMIZATION SYSTEM (CVRPTW-P)")
    print("=" * 65)

    # Step 1: Generate synthetic traffic dataset
    os.makedirs("data", exist_ok=True)
    traffic_df = generate_synthetic_traffic_data(n_samples=6000)
    traffic_df.to_csv("data/synthetic_traffic.csv", index=False)
    print(f"[1/4] Generated synthetic traffic dataset: {len(traffic_df)} records -> data/synthetic_traffic.csv")

    # Step 2: Train 128-64-32 DNN
    print("[2/4] Training Deep Neural Network (128-64-32, BatchNorm, Dropout 0.2)...")
    predictor = TravelTimePredictor()
    result = predictor.train(traffic_df, verbose=0)
    predictor.save("models")
    m = result["metrics"]
    print(f"      DNN Evaluation -> MAE: {m['MAE']} min | RMSE: {m['RMSE']} min | R2: {m['R2']} | Epochs: {m['epochs_trained']}")

    # Step 3: Load Solomon C101 & predict NxN travel-time matrix
    nodes_df = load_solomon_instance("C101", num_customers=25)
    dist_matrix = compute_distance_matrix(nodes_df)
    time_matrix = predictor.predict_travel_time_matrix(
        dist_matrix,
        hour_of_day=9,
        day_of_week=1,
        traffic_level=3.8,
        weather="Light Rain",
        road_type="Urban",
    )
    print(f"[3/4] Predicted {time_matrix.shape[0]}x{time_matrix.shape[1]} travel-time matrix via DNN (single forward pass).")

    # Step 4: Solve & compare CVRPTW-P vs Baselines
    num_vehicles = 5
    vehicle_capacity = 140
    print("[4/4] Running CVRPTW-P Optimizer (Google OR-Tools) vs Baselines...")

    ai_routes, ai_time = solve_cvrptw_p(
        nodes_df, dist_matrix, time_matrix, num_vehicles, vehicle_capacity, DEFAULT_WEIGHTS, time_limit_sec=8
    )
    nn_routes, nn_time = solve_nearest_neighbor(nodes_df, dist_matrix, num_vehicles, vehicle_capacity)
    cw_routes, cw_time = solve_clarke_wright(nodes_df, dist_matrix, num_vehicles, vehicle_capacity)

    ai_sum, _ = evaluate_solution("AI-CVRPTW-P (DNN + OR-Tools)", ai_routes, nodes_df, dist_matrix, time_matrix, vehicle_capacity, DEFAULT_WEIGHTS, ai_time)
    nn_sum, _ = evaluate_solution("Nearest Neighbor", nn_routes, nodes_df, dist_matrix, time_matrix, vehicle_capacity, DEFAULT_WEIGHTS, nn_time)
    cw_sum, _ = evaluate_solution("Clarke-Wright Savings", cw_routes, nodes_df, dist_matrix, time_matrix, vehicle_capacity, DEFAULT_WEIGHTS, cw_time)

    comp_df = pd.DataFrame([ai_sum, nn_sum, cw_sum])
    print("\n" + comp_df.to_string(index=False))
    print("\nSaved trained model to ./models/. Launch dashboard with: streamlit run app.py")


if __name__ == "__main__":
    main()
