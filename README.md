# AI-Based Intelligent Delivery Route Optimization System (CVRPTW-P)

An end-to-end AI delivery routing system combining a **Deep Neural Network (DNN)** travel-time predictor with a **Google OR-Tools** multi-vehicle **Capacitated Vehicle Routing Problem with Time Windows and Priority Penalties (CVRPTW-P)** optimizer and an interactive **Streamlit** dashboard.

### Team Members
- Dhruv Gadia (`S24CSEU0815`)
- Divya Kumar Srivastava (`S24CSEU0857`)
- Dhurv Prajapati (`S24CSEU0817`)
- Gadde Tanishq (`S24CSEU0793`)

---

## System Architecture

1. **Synthetic Traffic & Travel-Time Generator (`src/data_generator.py`)**:
   - Generates realistic non-linear traffic datasets capturing distance, traffic level, hour of day, day of week, weather condition, and road type (including multiplicative rain × rush-hour congestion effects).
   - Includes built-in **Solomon VRPTW** benchmark generators (`C101`, `R101`, `RC101`) plus a `.txt` parser for official Solomon benchmark files.
2. **DNN Travel-Time Predictor (`src/dnn_model.py`)**:
   - Architecture: `Input → Dense(128, ReLU) → BatchNorm → Dropout(0.2) → Dense(64, ReLU) → BatchNorm → Dropout(0.2) → Dense(32, ReLU) → Dense(1)`
   - Optimizer: `Adam`, Loss: `MSE`, Regularization: `EarlyStopping`.
   - Evaluates `MAE`, `RMSE`, and `R²`.
   - Predicts the complete $N \times N$ travel-time matrix in a single vectorized forward pass, avoiding $O(N^2)$ map API bottlenecks.
3. **CVRPTW-P Optimizer (`src/optimizer.py`)**:
   - Powered by Google OR-Tools (`PATH_CHEAPEST_ARC` + `GUIDED_LOCAL_SEARCH`).
   - Minimizes the combined weighted objective:
     $$\text{Total Cost} = \sum_{k,i,j} (w_1 d_{ij} + w_2 t_{ij}) x_{ijk} + \sum_{j} \left(w_3 \cdot \text{LatePenalty}_j + w_4 \cdot \text{PriorityPenalty}_j\right)$$
4. **Baselines & Evaluation (`src/baselines.py`, `src/evaluator.py`)**:
   - Compares AI-CVRPTW-P against **Nearest Neighbor** and **Clarke-Wright Savings** under the exact same objective and predicted travel-time matrix.
5. **Interactive Dashboard (`app.py`, `src/visualizer.py`)**:
   - Streamlit UI with Folium interactive route maps, Plotly training/evaluation charts, and CSV schedule export.

---

## Quick Start

### 1. Create and activate a virtual environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the DNN & run CLI benchmark
```bash
python train.py
```

### 4. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

## Team Members
- **Vignesh** (`s24cseu0153`)
- **Narayana** (`s24cseu1251`)
