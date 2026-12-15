"""
Model loading utilities.
"""

import json
import os

from dotenv import load_dotenv

load_dotenv()

def download_and_patch_model(model_id: str) -> None:
    """
    Download the model and fix the broken id2label in the config.
    The model was saved with float values (0.0, 1.0, 2.0) instead of string labels,
    which causes newer versions of transformers to reject the config.
    """
    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(repo_id=model_id, filename="config.json")
    print(config_path)
    with open(config_path) as f:
        config = json.load(f)

    config["id2label"] = {"0": "negative", "1": "neutral", "2": "positive"}
    config["label2id"] = {"negative": "0", "neutral": "1", "positive": "2"}

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"Patched config.json for {model_id}")


def load_classifier():
    """
    Load the sentiment classifier.

    Controlled by the MODEL_SOURCE environment variable:
      - "mlflow" (default) — loads from the MLflow Model Registry
      - "huggingface"       — loads directly from HuggingFace Hub (used in CI/prod)
    """
    model_source = os.getenv("MODEL_SOURCE", "mlflow")

    if model_source == "huggingface":
        hf_model_id = os.getenv("HF_MODEL_ID", "baptle/FinBERT_market_based")
        print(f"Loading model from HuggingFace: {hf_model_id}")
        try:
            download_and_patch_model(hf_model_id)

            from transformers import pipeline

            classifier = pipeline(
                "text-classification",
                model=hf_model_id,
                tokenizer=hf_model_id,
                device="cpu"
            )
            result = classifier("The company reported record profits this quarter.")
            assert result and result[0]["label"] in {"positive", "negative", "neutral"}
            print(f"Model loaded and inference OK  -->  {result[0]}")
            return classifier
        except Exception as e:
            print(f"[FAIL] Model check failed: {e}")
            raise

    import mlflow.transformers

    model_name = os.getenv("MODEL_NAME", "finbert")
    model_alias = os.getenv("MODEL_STAGE", "production")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    print(f"Loading model from MLflow: models:/{model_name}@{model_alias}")
    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.transformers.load_model(f"models:/{model_name}@{model_alias}")
