"""
Model quality check (drift) using deepchecks

Run:
    python scripts/run_deepchecks.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import yaml
from deepchecks.nlp import TextData
from deepchecks.nlp.checks import PredictionDrift, PropertyDrift
from dotenv import load_dotenv

from app.utils import load_classifier

load_dotenv()


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)["deepchecks"]


def run_predictions(classifier, texts: list[str]) -> list[str]:
    results = classifier(texts, batch_size=32)
    return [r["label"] for r in results]


def main():
    params = load_params()
    property_drift_threshold = params["property_drift_threshold"]
    prediction_drift_threshold = params["prediction_drift_threshold"]

    print("Loading production model...")

    classifier = load_classifier()

    stream_df = pd.read_csv("data/stream.csv")
    test_df = pd.read_csv("data/test.csv")

    stream_texts = stream_df["text"].tolist()
    test_texts = test_df["text"].tolist()

    # Initialize the TextData objects
    stream_text_data = TextData(raw_text=stream_texts, task_type="text_classification")
    test_text_data = TextData(raw_text=test_texts, task_type="text_classification")

    # Compute the default properties
    stream_text_data.calculate_builtin_properties()
    test_text_data.calculate_builtin_properties()

    # Compute NLP Property Drift 
    property_check_result = PropertyDrift().run(stream_text_data, test_text_data)
    property_result_value = property_check_result.value
    
    # Extract the sentiment drift score and compare against the threshold 
    sentiment_drift_score = property_result_value["Sentiment"]["Drift score"]
    if sentiment_drift_score > property_drift_threshold:
        print(f"Error: The Property Sentiment Drift score of {sentiment_drift_score} exceeds the threshold")
        sys.exit(1)

    print(f"Info: Property Drift check PASSED with score: {sentiment_drift_score}")

    # Run predictions on stream and test texts 
    stream_labels = run_predictions(classifier, stream_texts)
    test_labels = run_predictions(classifier, test_texts)

    # Compute the Prediction Drift
    prediction_check_result = PredictionDrift().run(
        train_dataset=stream_text_data, 
        test_dataset=test_text_data,
        train_predictions=stream_labels, 
        test_predictions=test_labels,
        model_classes=["negative", "neutral", "positive"]
    )
    prediction_result_value = prediction_check_result.value

    # Extract the Drift score and compare against the threshold
    prediction_drift_score = prediction_result_value["Drift score"]
    if prediction_drift_score > prediction_drift_threshold:
        print(f"Error: The Prediction Drift score of {prediction_drift_score} exceeds the threshold")
        sys.exit(1)

    print(f"Info: Prediction Drift check PASSED with score: {prediction_drift_score}")


if __name__ == "__main__":
    main()
