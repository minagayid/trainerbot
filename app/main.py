"""Local, manually stepped synthetic jobs. No worker or external provider."""
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field


class JobSpec(BaseModel, extra="forbid"):
    steps: int = Field(strict=True, ge=1, le=100)
    fail_at: int | None = Field(default=None, strict=True, ge=1, le=100)


class Checkpoint(BaseModel, extra="forbid"):
    completed: int = Field(strict=True, ge=0, le=99)


def create_app(database: str = "trainerbot.sqlite3", *, capacity: int = 500) -> FastAPI:
    app = FastAPI(title="TrainerBot")

    @contextmanager
    def session(write=False):
        with closing(sqlite3.connect(Path(database))) as db, db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS synthetic_jobs (
                    id TEXT PRIMARY KEY, state TEXT NOT NULL, steps INTEGER NOT NULL,
                    fail_at INTEGER, completed INTEGER DEFAULT 0,
                    subtotal INTEGER DEFAULT 0, error TEXT
                )
            """)
            yield db

    def read(db, job_id):
        row = db.execute("SELECT * FROM synthetic_jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Job not found")
        job = dict(row)
        subtotal = job.pop("subtotal")
        job["result"] = subtotal if job["state"] == "succeeded" else None
        return job

    def active(db, job_id):
        job = read(db, job_id)
        if job["state"] not in ("queued", "running"):
            raise HTTPException(409, "Job already finished")
        return job

    @app.get("/health")
    def health():
        return {"status": "ok", "role": "chief-ai-scientist"}

    @app.post("/jobs", status_code=201)
    def enqueue(spec: JobSpec):
        if spec.fail_at is not None and spec.fail_at > spec.steps:
            raise HTTPException(422, "Failure step exceeds job length")
        with session(write=True) as db:
            if db.execute("SELECT count(*) FROM synthetic_jobs").fetchone()[0] >= capacity:
                raise HTTPException(429, "Storage full. Remove a finished job first.")
            job_id = uuid4().hex
            db.execute(
                "INSERT INTO synthetic_jobs (id, state, steps, fail_at) VALUES (?, 'queued', ?, ?)",
                (job_id, spec.steps, spec.fail_at),
            )
            return read(db, job_id)

    @app.get("/jobs/{job_id}")
    def status(job_id: str):
        with session() as db:
            return read(db, job_id)

    @app.post("/jobs/{job_id}/step")
    def step(job_id: str, checkpoint: Checkpoint):
        """Advance one checkpoint, including after a restart."""
        with session(write=True) as db:
            job = active(db, job_id)
            if checkpoint.completed != job["completed"]:
                raise HTTPException(409, "Stale checkpoint. Read the job before resuming.")
            n = job["completed"] + 1
            if n == job["fail_at"]:
                db.execute(
                    "UPDATE synthetic_jobs SET state='failed', error='synthetic_failure' WHERE id=?",
                    (job_id,),
                )
            else:
                state = "succeeded" if n == job["steps"] else "running"
                db.execute(
                    "UPDATE synthetic_jobs SET state=?, completed=?, subtotal=subtotal+? WHERE id=?",
                    (state, n, n * n, job_id),
                )
            return read(db, job_id)

    @app.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        with session(write=True) as db:
            active(db, job_id)
            db.execute("UPDATE synthetic_jobs SET state='cancelled' WHERE id=?", (job_id,))
            return read(db, job_id)

    @app.delete("/jobs/{job_id}", status_code=204)
    def remove_finished(job_id: str):
        with session(write=True) as db:
            if read(db, job_id)["state"] in ("queued", "running"):
                raise HTTPException(409, "Cancel the job first")
            db.execute("DELETE FROM synthetic_jobs WHERE id=?", (job_id,))
            return Response(status_code=204)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
