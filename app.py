"""Streamlit Dashboard for AI-Based Intelligent Delivery Route Optimization System (CVRPTW-P)."""

import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import folium_static

from src.config import (
    DEFAULT_WEIGHTS,
    WEATHER_OPTIONS,
    ROAD_TYPE_OPTIONS,
    DAY_NAMES,
)
from src.data_generator import (
    generate_synthetic_traffic_data,
    load_solomon_instance,
    parse_solomon_txt,
    compute_distance_matrix,
)
from src.optimizer import solve_cvrptw_p
from src.dnn_model import TravelTimePredictor
from src.baselines import solve_nearest_neighbor, solve_clarke_wright
from src.evaluator import evaluate_solution
from src.visualizer import (
    create_route_map,
    plot_training_history,
    plot_pred_vs_actual,
    plot_baseline_comparison,
)

st.set_page_config(
    page_title="AI Delivery Route Optimizer (CVRPTW-P)",
    page_icon="🚚",
    layout="wide",
)

st.title("AI-Based Intelligent Delivery Route Optimization System")
st.caption("Capacitated Vehicle Routing Problem with Time Windows & Priority Penalties (CVRPTW-P) | DNN Travel-Time Predictor + Google OR-Tools")

# ---------------- Sidebar Configuration ----------------
st.sidebar.header("1. Benchmark & Fleet Setup")
data_source = st.sidebar.radio("Customer Data Source", ["Built-in Solomon Instance", "Upload Solomon .txt"])

if data_source == "Built-in Solomon Instance":
    instance_type = st.sidebar.selectbox("Solomon Instance", ["C101", "R101", "RC101"])
    num_customers = st.sidebar.slider("Number of Customers", min_value=10, max_value=50, value=25, step=5)
    nodes_df = load_solomon_instance(instance_type, num_customers=num_customers)
else:
    uploaded = st.sidebar.file_uploader("Upload Solomon VRPTW .txt file", type=["txt"])
    max_cust = st.sidebar.slider("Max Customers to Load", min_value=10, max_value=60, value=25, step=5)
    if uploaded is not None:
        nodes_df = parse_solomon_txt(uploaded.read().decode("utf-8"), max_customers=max_cust)
    else:
        st.sidebar.info("No file uploaded yet — defaulting to Solomon C101.")
        nodes_df = load_solomon_instance("C101", num_customers=25)

num_vehicles = st.sidebar.slider("Fleet Size (Vehicles)", min_value=2, max_value=12, value=5)
vehicle_capacity = st.sidebar.slider("Vehicle Capacity (units)", min_value=60, max_value=300, value=140, step=10)

st.sidebar.header("2. Traffic & Weather Scenario")
hour_of_day = st.sidebar.slider("Hour of Day", 0, 23, 9)
day_name = st.sidebar.selectbox("Day of Week", DAY_NAMES, index=1)
day_of_week = DAY_NAMES.index(day_name)
traffic_level = st.sidebar.slider("Traffic Congestion Level (1-5)", 1.0, 5.0, 3.6, 0.2)
weather = st.sidebar.selectbox("Weather Condition", WEATHER_OPTIONS, index=1)
road_type = st.sidebar.selectbox("Dominant Road Type", ROAD_TYPE_OPTIONS, index=2)

st.sidebar.header("3. Objective Weights")
w1 = st.sidebar.number_input("w1 (Distance Weight)", value=DEFAULT_WEIGHTS["w1_distance"], step=0.5, min_value=0.0)
w2 = st.sidebar.number_input("w2 (Travel Time Weight)", value=DEFAULT_WEIGHTS["w2_time"], step=0.5, min_value=0.0)
w3 = st.sidebar.number_input("w3 (Late Penalty / min)", value=DEFAULT_WEIGHTS["w3_late_penalty"], step=1.0, min_value=0.0)
w4 = st.sidebar.number_input("w4 (Priority Penalty Factor)", value=DEFAULT_WEIGHTS["w4_priority_penalty"], step=1.0, min_value=0.0)
solver_time = st.sidebar.slider("OR-Tools Time Limit (sec)", 2, 20, 6)

weights = {
    "w1_distance": w1,
    "w2_time": w2,
    "w3_late_penalty": w3,
    "w4_priority_penalty": w4,
}

# Initialize session state for DNN model
if "predictor" not in st.session_state:
    if os.path.exists("models/travel_time_dnn.keras"):
        st.session_state["predictor"] = TravelTimePredictor.load("models")
    else:
        st.session_state["predictor"] = None
if "train_eval" not in st.session_state:
    st.session_state["train_eval"] = None

dist_matrix = compute_distance_matrix(nodes_df)

# ---------------- Tabs ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Dataset Explorer",
    "DNN Travel-Time Model",
    "CVRPTW-P Route Optimizer",
    "Baseline Comparison",
])

# --- TAB 1: Dataset Explorer ---
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", len(nodes_df) - 1)
    c2.metric("Total Demand", int(nodes_df["demand"].sum()))
    c3.metric("Fleet Capacity", num_vehicles * vehicle_capacity)
    c4.metric("High-Priority Stops", int((nodes_df["priority"] == "High").sum()))

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("Customer Nodes (Solomon VRPTW + Priority)")
        st.dataframe(nodes_df[["customer_id", "x", "y", "demand", "ready_time", "due_date", "service_time", "priority"]], use_container_width=True, height=360)
    with col_right:
        st.subheader("Spatial Distribution")
        fig_pts = px.scatter(
            nodes_df,
            x="x",
            y="y",
            color="priority",
            size="demand",
            size_max=18,
            hover_data=["customer_id", "ready_time", "due_date"],
            title="Depot & Customer Coordinates",
            template="plotly_white",
            height=360,
        )
        st.plotly_chart(fig_pts, use_container_width=True)

# --- TAB 2: DNN Travel-Time Predictor ---
with tab2:
    st.subheader("Deep Neural Network (128 → 64 → 32) Travel-Time Predictor")
    st.markdown(
        "Architecture: `Input → Dense(128, ReLU) → BatchNorm → Dropout(0.2) → Dense(64, ReLU) → BatchNorm → Dropout(0.2) → Dense(32, ReLU) → Dense(1)`  \n"
        "Optimizer: **Adam** | Loss: **MSE** | Regularization: **Early Stopping**"
    )

    col_btn1, col_btn2 = st.columns([1, 2])
    n_samples = col_btn1.number_input("Synthetic Training Samples", min_value=1500, max_value=15000, value=5000, step=500)
    epochs = col_btn1.slider("Max Epochs", 20, 120, 60, 10)

    if col_btn1.button("Train / Retrain DNN Model", type="primary"):
        with st.spinner("Generating synthetic traffic data and training DNN..."):
            traffic_df = generate_synthetic_traffic_data(n_samples=int(n_samples))
            predictor = TravelTimePredictor()
            eval_out = predictor.train(traffic_df, epochs=int(epochs), verbose=0)
            predictor.save("models")
            st.session_state["predictor"] = predictor
            st.session_state["train_eval"] = eval_out
        st.success("DNN trained and saved to `./models/`.")

    predictor = st.session_state["predictor"]
    if predictor is not None:
        m = predictor.metrics
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("MAE (min)", m.get("MAE", "—"))
        mc2.metric("RMSE (min)", m.get("RMSE", "—"))
        mc3.metric("R² Score", m.get("R2", "—"))
        mc4.metric("Epochs Trained", m.get("epochs_trained", "—"))

        c_left, c_right = st.columns(2)
        if predictor.history:
            c_left.plotly_chart(plot_training_history(predictor.history), use_container_width=True)
        if st.session_state["train_eval"] is not None:
            c_right.plotly_chart(
                plot_pred_vs_actual(
                    st.session_state["train_eval"]["y_test"],
                    st.session_state["train_eval"]["y_pred"],
                ),
                use_container_width=True,
            )

        # Live NxN Matrix Preview
        time_matrix = predictor.predict_travel_time_matrix(
            dist_matrix, hour_of_day, day_of_week, traffic_level, weather, road_type
        )
        st.subheader(f"Predicted {time_matrix.shape[0]}×{time_matrix.shape[1]} Travel-Time Matrix (min)")
        fig_hm = px.imshow(
            time_matrix,
            color_continuous_scale="YlOrRd",
            labels=dict(x="To Node", y="From Node", color="Minutes"),
            height=400,
        )
        st.plotly_chart(fig_hm, use_container_width=True)
    else:
        st.info("Click **Train / Retrain DNN Model** above (or run `python train.py`) to initialize the travel-time predictor.")

# --- TAB 3 & 4: Optimization & Baseline Comparison ---
predictor = st.session_state["predictor"]

with tab3:
    st.subheader("Multi-Vehicle CVRPTW-P Optimization (Google OR-Tools)")
    if predictor is None:
        st.warning("Train or load the DNN model in the **DNN Travel-Time Model** tab first.")
    else:
        if st.button("Optimize Delivery Routes & Run Baselines", type="primary"):
            with st.spinner("Predicting travel-time matrix and solving CVRPTW-P..."):
                t_mat = predictor.predict_travel_time_matrix(
                    dist_matrix, hour_of_day, day_of_week, traffic_level, weather, road_type
                )
                ai_routes, ai_t = solve_cvrptw_p(
                    nodes_df, dist_matrix, t_mat, num_vehicles, vehicle_capacity, weights, solver_time
                )
                nn_routes, nn_t = solve_nearest_neighbor(nodes_df, dist_matrix, num_vehicles, vehicle_capacity)
                cw_routes, cw_t = solve_clarke_wright(nodes_df, dist_matrix, num_vehicles, vehicle_capacity)

                ai_sum, ai_stops = evaluate_solution("AI-CVRPTW-P (DNN + OR-Tools)", ai_routes, nodes_df, dist_matrix, t_mat, vehicle_capacity, weights, ai_t)
                nn_sum, nn_stops = evaluate_solution("Nearest Neighbor", nn_routes, nodes_df, dist_matrix, t_mat, vehicle_capacity, weights, nn_t)
                cw_sum, cw_stops = evaluate_solution("Clarke-Wright Savings", cw_routes, nodes_df, dist_matrix, t_mat, vehicle_capacity, weights, cw_t)

                st.session_state["opt_results"] = {
                    "ai_routes": ai_routes,
                    "ai_sum": ai_sum,
                    "ai_stops": ai_stops,
                    "comp_df": pd.DataFrame([ai_sum, nn_sum, cw_sum]),
                }

        if "opt_results" in st.session_state:
            res = st.session_state["opt_results"]
            s = res["ai_sum"]

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Objective Cost", s["Objective Cost"])
            k2.metric("Total Distance (km)", s["Total Distance (km)"])
            k3.metric("Travel Time (min)", s["Travel Time (min)"])
            k4.metric("Late Deliveries", s["Late Deliveries"])
            k5.metric("Avg Utilization", f"{s['Avg Utilization (%)']}%")

            st.subheader("Interactive Vehicle Route Map")
            fmap = create_route_map(nodes_df, res["ai_routes"], res["ai_stops"])
            folium_static(fmap, width=900, height=500)
            st.download_button("Open / Download Full Map (HTML)", fmap.get_root().render(), file_name="route_map.html", mime="text/html")

            st.subheader("Vehicle-Wise Delivery Schedule")
            st.dataframe(res["ai_stops"], use_container_width=True, height=320)
            csv_bytes = res["ai_stops"].to_csv(index=False).encode("utf-8")
            st.download_button("Download Route Schedule (CSV)", csv_bytes, file_name="optimized_routes.csv", mime="text/csv")
        else:
            st.info("Click **Optimize Delivery Routes & Run Baselines** to generate routes.")

with tab4:
    st.subheader("AI-CVRPTW-P vs Classical Baselines")
    if "opt_results" in st.session_state:
        comp_df = st.session_state["opt_results"]["comp_df"]
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Improvement callouts
        ai_cost = comp_df.loc[0, "Objective Cost"]
        nn_cost = comp_df.loc[1, "Objective Cost"]
        cw_cost = comp_df.loc[2, "Objective Cost"]
        imp_nn = ((nn_cost - ai_cost) / nn_cost * 100.0) if nn_cost > 0 else 0.0
        imp_cw = ((cw_cost - ai_cost) / cw_cost * 100.0) if cw_cost > 0 else 0.0

        ic1, ic2 = st.columns(2)
        ic1.metric("Cost Reduction vs Nearest Neighbor", f"{imp_nn:.1f}%")
        ic2.metric("Cost Reduction vs Clarke-Wright Savings", f"{imp_cw:.1f}%")

        st.plotly_chart(plot_baseline_comparison(comp_df), use_container_width=True)
    else:
        st.info("Run optimization in the **CVRPTW-P Route Optimizer** tab to view baseline comparisons.")
