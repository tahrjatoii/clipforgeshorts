## ClipForge AI — Complete Setup Guide

### What's in this folder

```
clipforge/
├── main.py          ← FastAPI server (handles HTTP requests)
├── pipeline.py      ← Core AI pipeline (download → transcribe → cut)
├── storage.py       ← Job state management
├── frontend.html    ← UI that connects to the real backend
├── requirements.txt ← All Python packages
└── .env.example     ← API keys template
```

---

### Step 1 — Install System Tools

**FFmpeg** (required for video processing):
```bash
# Mac
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# Windows
winget install ffmpeg
# or download from https://ffmpeg.org/download.html
```

Verify it works:
```bash
ffmpeg -version
ffprobe -version
```

---

### Step 2 — Python Environment

```bash
cd clipforge

# Create virtual environment
python -m venv venv

# Activate it
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# Install all packages
pip install -r requirements.txt
```

**Note on Whisper + PyTorch:**
- CPU-only (most laptops): works out of the box, ~1-3 min per clip
- With NVIDIA GPU: replace torch install line in requirements.txt for 10× speed

---

### Step 3 — Set Your API Keys

```bash
cp .env.example .env
```

Edit `.env`:
```
OPENAI_API_KEY=sk-your-real-key-here
WHISPER_MODEL=base
```

Get your OpenAI key at: https://platform.openai.com/api-keys

---

### Step 4 — Run the Backend

```bash
uvicorn main:app --reload --port 8000
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
```

Test it:
```bash
curl http://localhost:8000/api/health
# → {"status":"ok","version":"1.0.0"}
```

---

### Step 5 — Open the Frontend

Just open `frontend.html` in your browser (double-click it).

The green "✓ Backend connected" badge in the top-right confirms it's working.

---

### Step 6 — Generate Your First Clips

1. Paste any YouTube URL
2. Set duration, platform, caption style
3. Click **⚡ Generate Clips**
4. Watch the live progress — real AI processing happening
5. Download your MP4 files when done

---

### Output Files

Generated clips are saved to:
```
clipforge/
└── output/
    └── {job-id}/
        ├── clip_01.mp4
        ├── clip_02.mp4
        └── ...
```

---

### Troubleshooting

| Problem | Fix |
|---------|-----|
| `ffmpeg: command not found` | Install FFmpeg (Step 1) |
| `ModuleNotFoundError: whisper` | Run `pip install openai-whisper` |
| `openai.AuthenticationError` | Check your OPENAI_API_KEY in .env |
| `yt_dlp.DownloadError` | Video may be private/region-locked |
| Frontend shows "Backend offline" | Make sure `uvicorn` is running on port 8000 |
| Processing is slow | Normal on CPU — use `WHISPER_MODEL=tiny` for speed |

---

### Estimated Processing Time (base Whisper, CPU)

| Video Length | Time |
|--------------|------|
| 10 minutes | ~2-3 min |
| 30 minutes | ~5-8 min |
| 1 hour | ~12-18 min |
| 2 hours | ~25-40 min |

With a GPU (CUDA): **5-10× faster**

---

### Going to Production

When you're ready to deploy publicly:

1. **Server**: Deploy to Railway, Render, or AWS EC2
2. **Storage**: Move clips to S3 (add `boto3` + S3 upload to pipeline.py)
3. **Auth**: Add user accounts with `fastapi-users`
4. **Queue**: Replace background tasks with Celery + Redis for multi-user
5. **Database**: Replace `storage.py` in-memory dict with PostgreSQL

Cost estimate for 100 users/day: ~$50-80/month
