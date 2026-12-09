"""Load test for the API: single-record /predict calls for both models, with explanations on (the slower path).

    locust -f loadtest/locustfile.py --headless -u 10 -r 10 -t 60s --host http://127.0.0.1:8000

Run by `python -m linerisk.reproduce`, which writes p50/p95/p99 to results/latency.json.
"""

import random

from locust import HttpUser, between, task

AI4I = {
    "machine_type": "L",
    "air_temp_k": 300.0,
    "process_temp_k": 310.0,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40.0,
    "tool_wear_min": 100,
}
rng = random.Random(0)
SECOM = [{f"f{i:03d}": (None if rng.random() < 0.05 else rng.gauss(0, 1)) for i in range(590)} for _ in range(20)]


class ApiUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task(1)
    def ai4i(self):
        rec = AI4I | {"torque_nm": round(rng.uniform(10, 70), 1), "tool_wear_min": rng.randint(0, 240)}
        self.client.post("/predict", json={"model": "ai4i_failure", "records": [rec]}, name="predict ai4i_failure (1 record, explain)")

    @task(1)
    def secom(self):
        self.client.post(
            "/predict",
            json={"model": "secom_yield", "records": [{"features": rng.choice(SECOM)}]},
            name="predict secom_yield (1 record, 590 inputs, explain)",
        )
