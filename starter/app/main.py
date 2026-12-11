"""
Sentiment Prediction API.

Endpoints:
    GET  /health          — service health status
    POST /predict         — single headline sentiment
    POST /predict/batch   — batch headline sentiment
    GET  /metrics         — Prometheus metrics
"""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from utils import load_classifier
import time

import logging
import json
from datetime import datetime, UTC
logger= logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)

def log(level: str, message: str, **kwargs) -> None:
    """
    A structured logging helper that emits each log entry as a JSON
    object containing at least a timestamp, level, and message field.
    """
    level_clean = level.strip().upper()
    json_dict = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level_clean,
        "message": message
    }

    for k, v in kwargs.items():
        if k in ['timestamp', 'level', 'message']:
            # Ignore core fields if passed through kwargs
            continue
        # Append the key-value pair from kwargs to the json dict
        json_dict[k] = v

    json_obj = json.dumps(json_dict, default=str)

    if level_clean == 'INFO':
        logger.info(json_obj)
    elif level_clean == 'WARNING':
        logger.warning(json_obj)
    elif level_clean == 'ERROR':
        logger.error(json_obj)
    elif level_clean == 'CRITICAL':
        logger.critical(json_obj)
    else:
        # Fallback to info
        logger.info(json_obj)


# TODO (Task 6)
# Define the following Prometheus metrics:
# 1. A Counter for the total number of prediction requests, labelled by sentiment.
# 2. A Histogram for prediction latency in milliseconds.
# 3. A Counter for the total number of prediction errors.
# Then instrument run_predictions() to update each metric accordingly.
# Documentation: https://prometheus.io/docs/concepts/metric_types/
PREDICTION_REQUESTS = None
PREDICTION_LATENCY = None
PREDICTION_ERRORS = None

load_dotenv()

classifiers = {}


class PredictRequest(BaseModel):
    text: str


class PredictBatchRequest(BaseModel):
    texts: list[str]


class PredictionResult(BaseModel):
    text: str
    sentiment: str
    confidence: float
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    log("INFO", "Loading model...")
    classifiers["sentiment"] = load_classifier()
    log("INFO", "Model loaded successfully")
    yield
    classifiers.clear()
    log("INFO", "Model unloaded")


app = FastAPI(title="Sentiment Analysis API", lifespan=lifespan)


def run_predictions(texts: list[str]) -> list[PredictionResult]:
    """
    Helper for running predictions with observed latency.
    """
    try:
        for text in texts:
            if sum(1 for c in text if not c.isspace()) > 2000:
                log("WARNING", f"Input text starting with {text[:10]} exceeds 2000 characters. The model will truncate the text.")

        # Run batch inference and compute the latency in ms
        start_time = time.time_ns()
        outputs = classifiers["sentiment"](texts)
        end_time = time.time_ns()
        # Convert the difference from ns to ms
        latency_ms = (end_time - start_time) / 1_000_000

        # Build and return a list of PredictionResult objects from
        # the inference results
        prediction_results = []
        for i, output in enumerate(outputs):
            # Extract label and score from the response
            # Note: If the fields are missing, an exception is raised
            # and the case is logged as an error
            label = output["label"]
            score = output["score"]
            # Append the PredictionResult object with all fields initialized
            prediction_results.append(PredictionResult(
                text=texts[i],
                sentiment=label,
                confidence=score,
                latency_ms=latency_ms
            ))

            # TODO (Task 6): Observe latency_ms on PREDICTION_LATENCY and increment
            # PREDICTION_REQUESTS (labelled by sentiment) for each prediction.

            # Log each successful prediction
            log("INFO", "Successfully parsed the prediction", sentiment=label, confidence=score, latency_ms=latency_ms)
        return prediction_results
    except Exception as e:
        # TODO (Task 6): Increment PREDICTION_ERRORS
        # Log an unsuccessful prediction as an error 
        log("ERROR", f"An exception occurred while running a prediction: {e}")
        raise e

def run_prediction(text: str) -> PredictionResult:
    """
    Compatibility wrapper for a single-text prediction
    """
    result = run_predictions([text])[0]
    return result


# TODO (Task 6): Implement the /metrics endpoint.
# Return the Prometheus metrics in the correct format using generate_latest()
# and CONTENT_TYPE_LATEST.
# Documentation: https://prometheus.io/docs/instrumenting/exposition_formats/
@app.get("/metrics")
def metrics():
    raise NotImplementedError


@app.get("/health")
def health():
    if not classifiers.get("sentiment", None):
        raise HTTPException(status_code=503, detail="The sentiment classifier is not ready")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResult)
def predict(request: PredictRequest):
    # Make sure the model is ready
    if not classifiers.get("sentiment", None):
        raise HTTPException(status_code=503, detail="The sentiment classifier is not ready")
    
    # Extract the text from the request and validate 
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="The text in the request cannot be empty")

    # Run the prediction and return the result
    result = run_prediction(text)
    return result


@app.post("/predict/batch", response_model=list[PredictionResult])
def predict_batch(request: PredictBatchRequest):
    # Make sure the model is ready
    if not classifiers.get("sentiment", None):
        raise HTTPException(status_code=503, detail="The sentiment classifier is not ready")
    
    # Extract the text from the request and validate 
    texts = request.texts
    if not texts:
        raise HTTPException(status_code=422, detail="The text list in the request cannot be empty")

    # Run the predictions on the batch and return results
    results = run_predictions(texts)
    return results

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
    )
