AI-Based Intelligent Delivery Route Optimization System (CVRPTW-P)
An end-to-end AI delivery routing system combining a Deep Neural Network (DNN) travel-time predictor with a Google OR-Tools multi-vehicle Capacitated Vehicle Routing Problem with Time Windows and Priority Penalties (CVRPTW-P)optimizer and an interactive Streamlit dashboard.
Team Members
Team Members
- Vignesh (s24cseu0153)
- Narayana (s24cseu1251) 

System Architecture
1. Synthetic Traffic & Travel-Time Generator (src/data_generator.py):
  - Generates realistic non-linear traffic datasets capturing distance, traffic level, hour of day, day of week, weather condition, and road type (including multiplicative rain × rush-hour congestion effects).
  - Includes built-in Solomon VRPTW benchmark generators (C101, R101, RC101) plus a .txt parser for official Solomon benchmark files.
2. DNN Travel-Time Predictor (src/dnn_model.py):
  - Architecture: Input → Dense(128, ReLU) → BatchNorm → Dropout(0.2) → Dense(64, ReLU) → BatchNorm → Dropout(0.2) → Dense(32, ReLU) → Dense(1)
  - Optimizer: Adam, Loss: MSE, Regularization: EarlyStopping.
  - Evaluates MAE, RMSE, and R².
  - Predicts the complete N×N travel-time matrix in a single vectorized forward pass, avoiding O(N2) map API bottlenecks.
3. CVRPTW-P Optimizer (src/optimizer.py):
  - Powered by Google OR-Tools (PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH).
  - Minimizes the combined weighted objective:Total Cost=∑k,i,j(w1dij+w2tij)xijk+∑j(w3⋅LatePenaltyj+w4⋅PriorityPenaltyj)
4. Baselines & Evaluation (src/baselines.py, src/evaluator.py):
  - Compares AI-CVRPTW-P against Nearest Neighbor and Clarke-Wright Savings under the exact same objective and predicted travel-time matrix.
5. Interactive Dashboard (app.py, src/visualizer.py):
  - Streamlit UI with Folium interactive route maps, Plotly training/evaluation charts, and CSV schedule export.
Quick Start
1. Create and activate a virtual environment
python -m venv .venv# Windows:
.venv\Scripts\activate# macOS / Linux:source .venv/bin/activate
2. Install dependencies
pip install -r requirements.txt
3. Train the DNN & run CLI benchmark
python train.py
4. Launch the Streamlit Dashboard
streamlit run app.py
