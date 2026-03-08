"""
ClipForge AI — FastAPI Backend
Run: uvicorn main:app --reload --port 8000
"""

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
import uuid, os

from pipeline import run_pipeline
from storage import jobs  # in-memory job store (swap for Redis/DB in prod)

app = FastAPI(title="ClipForge AI", version="1.0.0")

# Allow your frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # lock down to your domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated clips as static files
os.makedirs("output", exist_ok=True)
app.mount("/clips", StaticFiles(directory="output"), name="clips")


# ── REQUEST / RESPONSE MODELS ──────────────────────────────────────────────

class ProcessRequest(BaseModel):
    url: str
    duration: int = 30          # seconds per clip: 15 / 30 / 45 / 60
    platform: str = "tiktok"    # tiktok | reels | shorts | linkedin
    caption_style: str = "bold" # bold | kinetic | minimal
    max_clips: int = 10         # how many clips to generate


class JobStatus(BaseModel):
    job_id: str
    status: str                 # queued | running | done | error
    progress: int               # 0-100
    current_step: str
    clips: list = []
    error: Optional[str] = None


# ── ENDPOINTS ──────────────────────────────────────────────────────────────

@app.post("/api/process", response_model=JobStatus)
async def start_processing(req: ProcessRequest, bg: BackgroundTasks):
    """Submit a video URL for processing. Returns a job_id to poll."""
    job_id = str(uuid.uuid4())

    # Initialize job in store
    jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "current_step": "Job queued…",
        "clips": [],
        "error": None,
    }

    # Kick off background processing (non-blocking)
    bg.add_task(run_pipeline, job_id, req.url, req.duration,
                req.platform, req.caption_style, req.max_clips)

    return JobStatus(job_id=job_id, **jobs[job_id])


@app.get("/api/job/{job_id}", response_model=JobStatus)
async def get_job(job_id: str):
    """Poll this endpoint every 2s to get live progress updates."""
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return JobStatus(job_id=job_id, **jobs[job_id])


@app.delete("/api/job/{job_id}")
async def cancel_job(job_id: str):
    """Cancel a running job."""
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    jobs[job_id]["status"] = "cancelled"
    return {"message": "Job cancelled"}


@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}
