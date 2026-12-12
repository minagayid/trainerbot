from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from unittest import TestCase

from fastapi.testclient import TestClient

from app.main import create_app


class SyntheticJobs(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = directory.name + "/jobs.sqlite3"
        self.client = TestClient(create_app(self.db))

    def create(self, **params):
        response = self.client.post("/jobs", json={"steps": 2, **params})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["state"], "queued")
        return "/jobs/" + response.json()["id"]

    def step(self, path, previous=0):
        return self.client.post(path + "/step", json={"completed": previous})

    def test_four_jobs_across_restarts(self):
        success, failure = self.create(), self.create(fail_at=1)
        cancelled, resumed = self.create(), self.create()
        self.assertEqual(self.step(success).json()["state"], "running")
        self.assertEqual(self.step(success, 1).json()["result"], 5)
        self.assertEqual(self.step(failure).json()["error"], "synthetic_failure")
        self.step(cancelled)
        self.assertEqual(self.client.post(cancelled + "/cancel").status_code, 200)
        self.step(resumed)
        paths = [success, failure, cancelled, resumed]
        snapshots = [self.client.get(p).json() for p in paths]
        self.assertEqual([s["state"] for s in snapshots],
                         ["succeeded", "failed", "cancelled", "running"])
        self.client = TestClient(create_app(self.db))
        self.assertEqual([self.client.get(p).json() for p in paths], snapshots)
        self.assertEqual(self.step(resumed, 1).json()["result"], 5)
        self.client = TestClient(create_app(self.db))
        self.assertEqual(self.client.get(resumed).json()["state"], "succeeded")
        for path in paths:
            self.assertEqual(self.step(path).status_code, 409)
            self.assertEqual(self.client.post(path + "/cancel").status_code, 409)

    def test_queue_limits_and_cleanup(self):
        self.client = TestClient(create_app(self.db, capacity=1))
        path = self.create()
        self.assertEqual(self.client.post("/jobs", json={"steps": 2}).status_code, 429)
        self.assertEqual(self.client.delete(path).status_code, 409)
        self.assertEqual(self.client.post(path + "/cancel").json()["state"], "cancelled")
        self.assertEqual(self.client.delete(path).status_code, 204)
        self.assertEqual(self.client.get(path).status_code, 404)
        self.create()

    def test_concurrent_steps_do_not_skip_checkpoints(self):
        path = self.create()
        with ThreadPoolExecutor(max_workers=2) as pool:
            codes = list(pool.map(lambda _: self.step(path).status_code, range(2)))
        self.assertEqual(sorted(codes), [200, 409])
        self.assertEqual(self.client.get(path).json()["completed"], 1)

    def test_only_bounded_synthetic_parameters(self):
        for body in [{"steps": 0}, {"steps": 101}, {"steps": True},
                     {"steps": 2, "fail_at": 3}, {"steps": 1, "url": "unused"}]:
            self.assertEqual(self.client.post("/jobs", json=body).status_code, 422)
