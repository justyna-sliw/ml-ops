"""
Integration tests for the Sentiment Analysis API.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import PredictBatchRequest, PredictionResult, PredictRequest, app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c

@pytest.mark.parametrize("text", [
    ("MSCI World Index Rises After Prolonged Decline Amid Asian Market Concerns"),
    ("Oil Retreats from High as Tropical Storm Alex Avoids Key Areas"),
    ("West Texas Intermediate Oil Rises on Cushing Inventory Drop")
])
def test_predict_returns_valid_response(client: TestClient, text: str):
    # Send the request with the text to the /predict endpoint as JSON encoded data
    payload = PredictRequest(text=text)
    response = client.post("/predict", json=payload.model_dump(mode="json"))
    # Validate the response and its data
    assert response.status_code == 200
    data = PredictionResult.model_validate(response.json())
    # Validate the attributes
    assert data.text == text
    assert data.sentiment in ["positive", "neutral", "negative"]
    assert 0.0 <= data.confidence <= 1.0
    assert data.latency_ms > 0.0


def test_predict_batch(client: TestClient):
    # Sample texts for testing predictions in a batch
    texts = [
        "MSCI World Index Rises After Prolonged Decline Amid Asian Market Concerns",
        "Oil Retreats from High as Tropical Storm Alex Avoids Key Areas",
        "West Texas Intermediate Oil Rises on Cushing Inventory Drop"
    ]
    # Send the request with the texts to the /predict/batch endpoint as JSON encoded data
    payload = PredictBatchRequest(texts=texts)
    response = client.post("/predict/batch", json=payload.model_dump(mode="json"))
    # Validate the response and the predictions
    assert response.status_code == 200
    predictions = [PredictionResult.model_validate(prediction) for prediction in response.json()]
    assert len(predictions) == len(texts)


def test_predict_batch_empty_list_returns_422(client: TestClient):
    # Set the texts attribute to be an empty list
    payload = PredictBatchRequest(texts=[])
    response = client.post("/predict/batch", json=payload.model_dump(mode="json"))
    # The empty list should raise an HTTP exception
    assert response.status_code == 422 
