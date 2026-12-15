"""
Load test for the Sentiment Analysis API.

Run: locust -f locustfile.py --host http://localhost:8000

Then open http://localhost:8089 to configure and start the test.
"""

import random

from locust import HttpUser, between, task

SAMPLE_HEADLINES = [
    "The company reported record profits and raised its dividend.",
    "The firm filed for bankruptcy after massive losses.",
    "Stocks closed flat on Friday amid low trading volume.",
    "Federal Reserve signals interest rate cuts later this year.",
    "Tech giant announces major layoffs amid revenue decline.",
    "Merger talks between the two firms collapsed overnight.",
    "Quarterly earnings beat analyst expectations by wide margin.",
    "Oil prices surge on supply concerns from the Middle East.",
]


class SentimentAPIUser(HttpUser):
    """
    Three load test tasks using the @task decorator:
    1. predict_single (weight 3): POST a randomly chosen headline to /predict
    2. predict_batch (weight 1): POST a random sample of 4 headlines to /predict/batch
    3. health_check (weight 1): GET /health
    """
    wait_time = between(5, 15) # simulate realistic user pacing

    @task(3)
    def predict_single(self):
        text = random.choice(SAMPLE_HEADLINES)
        self.client.post("/predict", json={"text": text})

    @task(1)
    def predict_batch(self):
        texts = random.sample(SAMPLE_HEADLINES, k=4)
        self.client.post("/predict/batch", json={"texts": texts})

    @task(1)
    def health_check(self):
        self.client.get("/health")