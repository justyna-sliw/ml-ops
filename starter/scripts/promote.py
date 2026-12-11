"""
Promote the latest version of the registered model to Production
if the weighted F1 score from the most recent evaluation run exceeds
the required threshold.

Run:
    python scripts/promote.py
"""
# TODO: Write a script that :
# 1- reads the F1 threshold from params.yaml,
# 2- fetches the weighted F1 score from the most recent MLflow evaluation run,
# 3- promotes the latest model version to a "production" alias if the score
# meets the threshold.
# 4- Print a clear message when the model does not qualify.
# Documentation: https://mlflow.org/docs/latest/model-registry.html

import yaml
from dotenv import load_dotenv
from mlflow import MlflowClient
import os

load_dotenv()


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)["promote"]


def get_latest_f1(client: MlflowClient, experiment_name: str) -> tuple[str, float]:
    """
    Return the run_id and f1_weighted of the most recent evaluation run.
    """    
    # Get the experiment by name 
    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        print(f"WARNING - Could not retrieve experiment '{experiment_name}'")
        return "", 0.0
    
    # Search for the most recent run using the returned experiment's id
    # Note: The default ordering is to sort by start_time DESC, then run_id
    experiment_id = experiment.experiment_id
    runs_sorted = client.search_runs(experiment_ids=[experiment_id])

    if len(runs_sorted) == 0:
        print(f"WARNING - The experiment '{experiment_name}' does not have any runs yet")
        return "", 0.0

    most_recent_run = runs_sorted[0]

    # Get the run id and f1 weighted metric from the run's attributes
    # Returns -1.0 for missing f1_weighted metric for downstream check
    run_id = most_recent_run.info.run_id
    f1_weighted = most_recent_run.data.metrics.get("f1_weighted", -1.0)
    return run_id, f1_weighted


def promote(client: MlflowClient, model_name: str):
    """
    Promote the latest version of the registered model by assigning it the "production" alias.
    """
    # Fetch all registered versions of the model by name
    # Note: The returned list contains mlflow.entities.model_registry.ModelVersion objects,
    # so only registered versions are returned
    model_versions = client.search_model_versions(
        filter_string=f"name='{model_name}'",
        order_by=["version DESC"]
    )

    if len(model_versions) == 0:
        print(f"WARNING - Model '{model_name}' could not be promoted due to having no registered versions")
        return

    # Get the latest version of the model and assign it the "production" alias
    latest_version = model_versions[0].version
    client.set_registered_model_alias(model_name, "production", latest_version)
    print("SUCCESS - Model promoted to production")


def main():
    # Use the same tracking uri, experiment name, and model name as in evaluate.py
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://host.docker.internal:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "model-evaluation")
    model_name = os.getenv("MODEL_NAME", "FinancialNewsSentimentClassifier")

    # Load the parameters and extract threshold
    params = load_params()
    threshold = params["f1_threshold"]

    # Initialize a Client of an MLflow Tracking Server and MLflow Registry Server
    client = MlflowClient(tracking_uri=tracking_uri) 

    # Get the run id and f1 weighted metric from the most recent run
    run_id, f1_weighted = get_latest_f1(client, experiment_name)

    # Print a message on the missing metric and return 
    if f1_weighted < 0:
        print(f"WARNING - Model cannot be promoted as the latest run '{run_id}' is missing the 'f1_weighted' metric.")
        return

    # Compare the metric value to the threshold to determine promotion
    if f1_weighted < threshold:
        # Do not promote if the value does not meet the threshold
        print(f"WARNING - The model is NOT promoted as {f1_weighted} does not meet the threshold.")
        return

    # Promote the model
    print("INFO - Model passed the threshold. Promoting the model...")
    promote(client, model_name)


if __name__ == "__main__":
    main()
