"""
Production monitoring stream for FinBERT sentiment API.

Reads headlines from data/stream.csv, sends them to the /predict endpoint,
and logs aggregated metrics to MLflow every WINDOW_SIZE predictions.

Each observation window logs:
    - Sentiment distribution (% positive, % negative, % neutral)
    - Average confidence score
    - Average latency (ms)

Run from the project root:
    python monitoring/stream.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mlflow
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = f"http://{os.getenv('API_HOST', 'localhost')}:{os.getenv('API_PORT', 8000)}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_MONITORING_EXPERIMENT = os.getenv("MLFLOW_MONITORING_EXPERIMENT", "finbert-monitoring")
WINDOW_SIZE = 50  # number of predictions per observation window
SLEEP_MS = 100    # delay between requests to simulate real traffic (ms)


def predict(text: str) -> dict:
    response = requests.post(
        f"{API_URL}/predict",
        json={"text": text},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def log_window(window: list[dict], window_idx: int) -> None:
    """Log aggregated metrics for one observation window to MLflow."""
    # Extract labels, scores, and latencies in ms from the result dicts
    labels = [result["sentiment"] for result in window]
    scores = [result["confidence"] for result in window]
    latencies_ms = [result["latency_ms"] for result in window]

    # Compute the sentiment distribution
    pct_positive = sum([1 for label in labels if label == 'positive']) / len(labels)
    pct_negative = sum([1 for label in labels if label == 'negative']) / len(labels)
    pct_neutral = sum([1 for label in labels if label == 'neutral']) / len(labels)

    # Compute the average confidence score
    avg_confidence = sum(scores) / len(scores)

    # Compute the average latency in ms
    avg_latency_ms = sum(latencies_ms) / len(latencies_ms)

    # Log the aggregates as MLflow metrics with window_idx as the step
    mlflow.log_metrics(
        {
            "pct_positive": pct_positive,
            "pct_negative": pct_negative,
            "pct_neutral": pct_neutral,
            "avg_confidence": avg_confidence,
            "avg_latency_ms": avg_latency_ms
        },
        step=window_idx
    )


def main():
    # Load headlines
    headlines_df = pd.read_csv("data/stream.csv")
    if "text" not in headlines_df.columns:
        print(f"ERROR - Expected 'text' as the column name, got: {headlines_df.columns}")
        sys.exit(1)
    
    print(f"INFO - Loaded {len(headlines_df)} headlines")

    # Set the tracking URI to localhost for this script
    mlflow.set_tracking_uri("http://localhost:5000")

    # Set the experiment and start an MLflow run for monitoring
    mlflow.set_experiment(MLFLOW_MONITORING_EXPERIMENT)
    with mlflow.start_run():
        # Initialize a window list for storing result dicts
        # and a window index to keep track of which window we're on
        window = []
        window_idx = 0
        for headline in headlines_df["text"]:
            # Predict the label for the headline
            result = predict(headline)

            # Append the result dict to the window deque
            window.append(result)

            if len(window) == WINDOW_SIZE:
                # Log if the window is full
                log_window(window, window_idx)

                # Clear the window and increment the index
                window = []
                window_idx += 1


if __name__ == "__main__":
    main()
