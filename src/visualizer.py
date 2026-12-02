"""Interactive Folium map and Plotly diagnostic/comparison charts (Section 3.4 & 3.5)."""

from typing import Dict, List

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import PRIORITY_COLORS, VEHICLE_COLORS


def create_route_map(
    nodes_df: pd.DataFrame,
    routes: List[List[int]],
    stop_df: pd.DataFrame,
) -> folium.Map:
    """Build an interactive Folium map displaying depot, customers, priorities, and vehicle routes."""
    depot = nodes_df.iloc[0]
    m = folium.Map(location=[depot["lat"], depot["lon"]], zoom_start=12, tiles="OpenStreetMap")

    # Lookup stop arrival/lateness details
    stop_lookup = {}
    if not stop_df.empty:
        for _, row in stop_df.iterrows():
            stop_lookup[int(row["Customer_ID"])] = row

    # Depot marker
    folium.Marker(
        location=[depot["lat"], depot["lon"]],
        popup=folium.Popup("<b>Depot (Warehouse)</b><br>Start / End Point", max_width=200),
        tooltip="Depot (Warehouse)",
        icon=folium.Icon(color="black", icon="home", prefix="fa"),
    ).add_to(m)

    # Draw vehicle routes
    for v_idx, route in enumerate(routes):
        color = VEHICLE_COLORS[v_idx % len(VEHICLE_COLORS)]
        coords = [[nodes_df.iloc[n]["lat"], nodes_df.iloc[n]["lon"]] for n in route]
        folium.PolyLine(
            locations=coords,
            color=color,
            weight=4,
            opacity=0.82,
            tooltip=f"Vehicle V{v_idx + 1} ({len(route) - 2} stops)",
        ).add_to(m)

    # Customer markers
    for idx in range(1, len(nodes_df)):
        row = nodes_df.iloc[idx]
        cid = int(row["customer_id"])
        priority = str(row["priority"])
        color = PRIORITY_COLORS.get(priority, "blue")

        info = stop_lookup.get(cid)
        if info is not None:
            popup_html = (
                f"<b>Customer #{cid}</b> ({priority} Priority)<br>"
                f"Vehicle: <b>{info['Vehicle']}</b> (Stop #{info['Stop_Seq']})<br>"
                f"Demand: {row['demand']}<br>"
                f"Window: [{int(row['ready_time'])}, {int(row['due_date'])}] min<br>"
                f"Arrival: <b>{info['Arrival_Min']} min</b> ({info['Status']})"
            )
        else:
            popup_html = (
                f"<b>Customer #{cid}</b> ({priority} Priority)<br>"
                f"Demand: {row['demand']}<br>"
                f"Window: [{int(row['ready_time'])}, {int(row['due_date'])}] min"
            )

        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=7 if priority == "High" else 5.5,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            popup=folium.Popup(popup_html, max_width=240),
            tooltip=f"Customer #{cid} | {priority}",
        ).add_to(m)

    return m


def plot_training_history(history: Dict[str, list]) -> go.Figure:
    """Plot DNN training & validation MSE loss curves."""
    epochs = list(range(1, len(history.get("loss", [])) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=history.get("loss", []), mode="lines", name="Train MSE"))
    if "val_loss" in history:
        fig.add_trace(go.Scatter(x=epochs, y=history["val_loss"], mode="lines", name="Val MSE"))
    fig.update_layout(
        title="DNN Training vs Validation Loss (MSE)",
        xaxis_title="Epoch",
        yaxis_title="Mean Squared Error",
        template="plotly_white",
        height=350,
    )
    return fig


def plot_pred_vs_actual(y_test: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """Scatter plot of DNN predicted travel time vs actual travel time."""
    sample_n = min(600, len(y_test))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_test[:sample_n],
            y=y_pred[:sample_n],
            mode="markers",
            marker=dict(size=5, opacity=0.6, color="#1f77b4"),
            name="Predictions",
        )
    )
    max_val = float(max(np.max(y_test[:sample_n]), np.max(y_pred[:sample_n])))
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            line=dict(color="#e63946", dash="dash"),
            name="Ideal (y = x)",
        )
    )
    fig.update_layout(
        title="DNN Predicted vs Actual Travel Time (min)",
        xaxis_title="Actual Travel Time (min)",
        yaxis_title="Predicted Travel Time (min)",
        template="plotly_white",
        height=350,
    )
    return fig


def plot_baseline_comparison(comp_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing AI-CVRPTW-P against classical baselines."""
    metrics_to_plot = [
        "Objective Cost",
        "Total Distance (km)",
        "Travel Time (min)",
        "Late Deliveries",
    ]
    melted = comp_df.melt(id_vars="Method", value_vars=metrics_to_plot, var_name="Metric", value_name="Value")
    fig = px.bar(
        melted,
        x="Metric",
        y="Value",
        color="Method",
        barmode="group",
        facet_col="Metric",
        facet_col_wrap=2,
        title="Performance Comparison: AI-CVRPTW-P vs Classical Baselines",
        template="plotly_white",
        height=520,
    )
    fig.update_yaxes(matches=None)
    fig.update_xaxes(matches=None, showticklabels=False)
    return fig
