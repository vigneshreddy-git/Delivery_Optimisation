"""Deep Neural Network (128-64-32) for travel-time prediction and NxN matrix generation."""

import json
import os
from typing import Dict, Tuple, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import (
    RANDOM_SEED,
    DNN_EPOCHS,
    DNN_BATCH_SIZE,
    DNN_LEARNING_RATE,
    DNN_PATIENCE,
)

NUMERIC_FEATURES = ["distance_km", "traffic_level", "hour_of_day", "day_of_week"]
CATEGORICAL_FEATURES = ["weather", "road_type"]
TARGET_COL = "travel_time_min"


class TravelTimePredictor:
    """DNN-based travel time regression model matching Section 3.1 architecture:
    Input -> Dense(128, ReLU) -> BatchNorm -> Dropout(0.2)
          -> Dense(64, ReLU)  -> BatchNorm -> Dropout(0.2)
          -> Dense(32, ReLU)  -> Dense(1)
    """

    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.metrics: Dict[str, float] = {}
        self.history: Dict[str, list] = {}

    def _build_preprocessor(self) -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ]
        )

    def _build_model(self, input_dim: int) -> keras.Model:
        tf.random.set_seed(RANDOM_SEED)
        model = keras.Sequential([
            layers.Input(shape=(input_dim,)),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(64, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dense(1, activation="linear"),
        ])
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=DNN_LEARNING_RATE),
            loss="mse",
            metrics=["mae"],
        )
        return model

    def train(
        self,
        df: pd.DataFrame,
        epochs: int = DNN_EPOCHS,
        batch_size: int = DNN_BATCH_SIZE,
        patience: int = DNN_PATIENCE,
        verbose: int = 0,
    ) -> Dict[str, Any]:
        """Preprocess data, train the 128-64-32 DNN with EarlyStopping, and evaluate."""
        X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        y = df[TARGET_COL].to_numpy(dtype=np.float32)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_SEED
        )

        self.preprocessor = self._build_preprocessor()
        X_train_proc = self.preprocessor.fit_transform(X_train)
        X_test_proc = self.preprocessor.transform(X_test)

        self.model = self._build_model(X_train_proc.shape[1])

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        )

        hist = self.model.fit(
            X_train_proc,
            y_train,
            validation_split=0.15,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=verbose,
        )

        self.history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}

        y_pred = self.model.predict(X_test_proc, verbose=0).flatten()
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))

        self.metrics = {
            "MAE": round(mae, 3),
            "RMSE": round(rmse, 3),
            "R2": round(r2, 4),
            "epochs_trained": len(self.history.get("loss", [])),
        }

        return {
            "metrics": self.metrics,
            "history": self.history,
            "y_test": y_test,
            "y_pred": y_pred,
        }

    def predict_travel_time_matrix(
        self,
        dist_matrix: np.ndarray,
        hour_of_day: int = 9,
        day_of_week: int = 1,
        traffic_level: float = 3.5,
        weather: str = "Clear",
        road_type: str = "Urban",
    ) -> np.ndarray:
        """Predict the full NxN travel-time matrix in a single batched DNN forward pass.

        Eliminates O(N^2) point-to-point map API calls (Section 2.2 & 3.2).
        """
        if self.model is None or self.preprocessor is None:
            raise RuntimeError("Model must be trained or loaded before predicting.")

        n = dist_matrix.shape[0]
        flat_dists = dist_matrix.flatten()

        features_df = pd.DataFrame({
            "distance_km": flat_dists,
            "traffic_level": np.full(n * n, traffic_level, dtype=float),
            "hour_of_day": np.full(n * n, hour_of_day, dtype=int),
            "day_of_week": np.full(n * n, day_of_week, dtype=int),
            "weather": [weather] * (n * n),
            "road_type": [road_type] * (n * n),
        })

        X_proc = self.preprocessor.transform(features_df)
        preds = self.model.predict(X_proc, verbose=0).flatten()
        preds = np.maximum(preds, 0.5)

        time_matrix = preds.reshape((n, n))
        np.fill_diagonal(time_matrix, 0.0)
        return np.round(time_matrix, 2)

    def save(self, model_dir: str = "models") -> None:
        """Persist Keras model, scikit-learn preprocessor, and evaluation metrics."""
        os.makedirs(model_dir, exist_ok=True)
        self.model.save(os.path.join(model_dir, "travel_time_dnn.keras"))
        joblib.dump(self.preprocessor, os.path.join(model_dir, "preprocessor.joblib"))
        with open(os.path.join(model_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"metrics": self.metrics, "history": self.history}, f, indent=2)

    @classmethod
    def load(cls, model_dir: str = "models") -> "TravelTimePredictor":
        """Load a previously saved TravelTimePredictor from disk."""
        model_path = os.path.join(model_dir, "travel_time_dnn.keras")
        prep_path = os.path.join(model_dir, "preprocessor.joblib")
        meta_path = os.path.join(model_dir, "metrics.json")

        if not (os.path.exists(model_path) and os.path.exists(prep_path)):
            raise FileNotFoundError(f"Saved model files not found in '{model_dir}'.")

        instance = cls()
        instance.model = keras.models.load_model(model_path)
        instance.preprocessor = joblib.load(prep_path)
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                instance.metrics = meta.get("metrics", {})
                instance.history = meta.get("history", {})
        return instance
