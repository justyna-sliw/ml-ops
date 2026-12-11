"""
Evaluate sentiment model on the test set and register it
in the MLflow Model Registry.

Run:
    python scripts/evaluate.py
"""

import os

import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import pipeline

import mlflow


load_dotenv()


def load_test_data(test_path: str) -> tuple[list[str], list[str]]:
    df = pd.read_csv(test_path)
    return df["text"].tolist(), df["label"].tolist()


def build_classifier(model_id: str):
    print(f"Loading {model_id}...")
    return pipeline(
        "text-classification",
        model=model_id,
        tokenizer=model_id,
        truncation=True,
        max_length=512,
    )


def run_inference(classifier, texts: list[str]) -> list[str]:
    print(f"Running inference on {len(texts)} samples...")
    results = classifier(texts, batch_size=32)
    return [r["label"] for r in results]


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted"),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted"),
    }


def main():
    model_id = os.getenv("HF_MODEL_ID", "baptle/FinBERT_market_based")
    test_path = os.path.join("data", "test.csv")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://host.docker.internal:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "mlflow_experiment")
    model_name = os.getenv("MODEL_NAME", "model")

    print(f"INFO - Tracking URI: {tracking_uri}")

    # Set the tracking uri and experiment name
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name) # creates the experiment if does not exist yet

    with mlflow.start_run() as run:
        # Load the data and build the classifier
        texts, y_true = load_test_data(test_path)
        classifier = build_classifier(model_id)

        # Log the model parameters
        mlflow.log_params({"model_id": model_id, "max_length": 512, "batch_size": 32})

        # Run the evaluation and compute metrics
        y_pred = run_inference(classifier, texts)
        metrics = compute_metrics(y_true, y_pred)
        
        # Log the computed metrics
        mlflow.log_metrics(metrics)

        # Print the results to the console for debugging 
        print("\nEvaluation Results:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred))

        # Log the model as an MLflow artifact and register as version 1
        # Note: Passsing the registered_model_name also creates a registered model 
        # if one with the given name does not exist
        mlflow.transformers.log_model(
            classifier, 
            name=model_name,
            registered_model_name=model_name 
        )


if __name__ == "__main__":
    main()
