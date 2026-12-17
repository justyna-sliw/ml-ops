# Real-Time Financial News Sentiment Service 

Production-style sentiment analysis service for financial news headlines, built with an end-to-end MLOps workflow including data versioning, model registration, API serving, containerized deployment, CI/CD, and monitoring.

Built as part of the Udacity AI Ops Engineer Nanodegree.



## Repository Structure

- `starter/app/` – inference API and application entrypoint
- `starter/dvc.yaml` / `starter/dvc.lock` - DVC pipeline definition
- `starter/data/` – local input data and versioned artifacts for testing and monitoring
- `starter/scripts/` - evaluation, promotion, and quality-check automation
- `starter/docker-compose.yml` – local service orchestration
- `starter/tests/` - automated tests for the prediction API
- `starter/examples/` - example deployment files for AWS services
- `.github/workflows/` - CI/CD pipeline definitions
- `starter/prometheus.yml` – Prometheus scrape configuration
- `starter/monitoring/` – streaming simulation and monitoring logic


## Getting Started

### Setup

1. Install the dependencies in `starter/requirements.txt` using Python 3.12.
2. Copy `.env.example` to `.env` and update the values for your environment.
3. Run `starter/scripts/smoke_test.py` to verify the model loads correctly and patch the label mappings in the local Hugging Face cache for consistent labeling across data processing, evaluation, inference, and monitoring.
4. From `starter`, run `dvc repro` to execute the data preparation pipeline.

### Model Evaluation and Registration (MLflow)

1. From `starter`, start the MLflow tracking server with `mlflow server` for local development. If the API will be run in Docker, bind the server to `0.0.0.0` and allow requests addressed as `host.docker.internal`.
2. Open the MLflow UI at `http://localhost:5000`.
3. Run `scripts/evaluate.py` to log the evaluation run and register the model candidate.
4. Run `scripts/promote.py` to promote the latest evaluation candidate if it meets the F1 threshold.


### Prediction API (FastAPI)

#### Run the API

Local

1. Start the FastAPI application locally:
```bash
python app/main.py
```

Docker / Docker Compose

1. Set `MLFLOW_TRACKING_URI` in your environment so the container can reach MLflow via `host.docker.internal`.
2. Build and start the services:

```bash
docker compose up -d --build
```

3. Optionally, inspect the logs:

```bash
docker compose logs -f
```

#### API Testing

1. From `starter`, run the integration test suite:

```bash
pytest tests/
```

2. Verify the health endpoint:

```bash
curl http://localhost:8000/health
```

3. Test the prediction endpoint with a sample payload:

```bash
curl --json '{"text": "U.S. and European Stocks Rise on Earnings Optimism and Analyst Upgrades"}' http://localhost:8000/predict
```

4. Verify that Prometheus metrics are exposed:

```bash
curl http://localhost:8000/metrics
```

#### Load Testing

1. Launch Locust:

```bash
locust -f scripts/locustfile.py --host http://localhost:8000
```

2. Open the Locust web UI at `http://localhost:8089`.
3. Configure and start the test to simulate concurrent requests against the API.

### CI/CD (AWS ECS)

This workflow requires an AWS account with programmatic IAM credentials. Running the deployment infrastructure may incur AWS charges.

1. Configure the GitHub repository secrets required for the deployment workflow: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, and `AWS_SESSION_TOKEN`.
2. Set up the AWS networking needed for deployment:
    - VPC and public subnet(s) with an Internet Gateway
    - Security group that allows inbound traffic
    - If exposing the task directly, allow inbound TCP `8000`
    - If using an Application Load Balancer, allow `80`/`443` to the ALB and route traffic to the task on port `8000`
3. Create the AWS resources referenced by the GitHub Actions workflow: ECR repository, ECS cluster, task definition, and ECS service. Set the desired task count to `0` initially so it does not launch before the image is available in ECR.  
4. Push to `main` to trigger the deployment workflow.
5. Verify the workflow run in GitHub Actions, then confirm ECS service and task health in AWS.
6. Test the deployed API using either the task public IP on port `8000` or the ALB DNS name.

### Monitoring

1. From `starter`, run `monitoring/stream.py` to simulate production traffic and log aggregated metrics to MLflow.
2. View the windowed metrics in the MLflow UI at `http://localhost:5000`.

## References

- [FinBERT Market Based](https://huggingface.co/baptle/FinBERT_market_based)
- [Financial Headlines Market Based](https://huggingface.co/datasets/baptle/financial_headlines_market_based)
- [HuggingFace Pipeline](https://huggingface.co/docs/transformers/pipeline_tutorial)
- [DVC](https://dvc.org/)
- [MLflow](https://mlflow.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Docker](https://www.docker.com/)
- [Prometheus](https://prometheus.io/)
- [Deepchecks](https://deepchecks.com/)
- [GitHub Actions](https://docs.github.com/en/actions)
- [Amazon ECR](https://docs.aws.amazon.com/ecr/)
- [AWS Fargate on ECS](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/getting-started-fargate.html)

## License

[License](../LICENSE.txt)