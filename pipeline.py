"""
ClipForge AI — Core Processing Pipeline

Full flow:
  URL → download → extract audio → transcribe → GPT-4 highlights
       → cut clips → crop 9:16 → burn captions → save MP4s
"""

import os, json, subprocess, textwrap, math
from pathlib import Path
from storage import jobs, update_job

# ── Optional imports (install via requirements.txt) ──────────────────────
try:
    import yt_dlp
except ImportError:
    yt_dlp = None

try:
    import whisper
except ImportError:
    whisper = None

try:
    from openai import OpenAI
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
except Exception:
    openai_client = None

OUTPUT_DIR = Path("output")
TEMP_DIR   = Path("temp")
OUTPUT_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════

def run_pipeline(job_id: str, url: str, duration: int,
                 platform: str, caption_style: str, max_clips: int):
    """
    Orchestrates all pipeline steps. Called as a background task by main.py.
    Updates jobs[job_id] at each step so the frontend can poll progress.
    """
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(exist_ok=True)
    tmp_dir = TEMP_DIR / job_id
    tmp_dir.mkdir(exist_ok=True)

    try:
        # ── Step 1: Download ──────────────────────────────────────────────
        update_job(job_id, status="running", progress=5,
                   current_step="Downloading video…")
        video_path = download_video(url, tmp_dir)

        # ── Step 2: Extract audio ─────────────────────────────────────────
        update_job(job_id, progress=15, current_step="Extracting audio…")
        audio_path = extract_audio(video_path, tmp_dir)

        # ── Step 3: Transcribe ────────────────────────────────────────────
        update_job(job_id, progress=30, current_step="Transcribing with Whisper…")
        transcript = transcribe_audio(audio_path)

        # ── Step 4: Find highlights ───────────────────────────────────────
        update_job(job_id, progress=50, current_step="AI detecting highlight moments…")
        highlights = find_highlights(transcript, duration, max_clips)

        # ── Step 5: Cut + crop + caption each clip ────────────────────────
        clips = []
        for i, hl in enumerate(highlights):
            pct = 55 + int((i / len(highlights)) * 40)
            update_job(job_id, progress=pct,
                       current_step=f"Generating clip {i+1} of {len(highlights)}…")

            clip_path = process_clip(
                video_path=video_path,
                start=hl["start"],
                end=hl["end"],
                clip_index=i + 1,
                output_dir=job_dir,
                platform=platform,
                words=get_words_in_range(transcript, hl["start"], hl["end"]),
                caption_style=caption_style,
                tmp_dir=tmp_dir,
            )

            clips.append({
                "id": i + 1,
                "title": hl.get("title", f"Clip {i+1}"),
                "reason": hl.get("reason", ""),
                "start": hl["start"],
                "end": hl["end"],
                "duration": hl["end"] - hl["start"],
                "virality_score": hl.get("virality_score", 75),
                "platform": platform,
                "url": f"/clips/{job_id}/clip_{i+1:02d}.mp4",
                "thumbnail": None,
            })

        # ── Done ──────────────────────────────────────────────────────────
        update_job(job_id, status="done", progress=100,
                   current_step="All clips ready!", clips=clips)

    except Exception as e:
        update_job(job_id, status="error", current_step="Processing failed",
                   error=str(e))
        print(f"[Pipeline error] {job_id}: {e}")
    finally:
        # Clean up temp files to save disk space
        cleanup_temp(tmp_dir)


# ══════════════════════════════════════════════════════════════════════════
#  STEP 1 — VIDEO DOWNLOAD
# ══════════════════════════════════════════════════════════════════════════

def download_video(url: str, tmp_dir: Path) -> Path:
    """
    Download video using yt-dlp.
    Supports YouTube, Vimeo, podcasts, direct MP4 links, and 1000+ sites.
    """
    output_path = tmp_dir / "video.%(ext)s"

    ydl_opts = {
        "outtmpl": str(output_path),
        "format": "bestvideo[height<=1080]+bestaudio/best[height<=1080]",
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        # Throttle to avoid rate-limiting
        "ratelimit": 5_000_000,   # 5 MB/s
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # Find the downloaded file
    for f in tmp_dir.glob("video.*"):
        if f.suffix in (".mp4", ".mkv", ".webm"):
            return f

    raise FileNotFoundError("Download failed — no video file found")


# ══════════════════════════════════════════════════════════════════════════
#  STEP 2 — AUDIO EXTRACTION
# ══════════════════════════════════════════════════════════════════════════

def extract_audio(video_path: Path, tmp_dir: Path) -> Path:
    """
    Extract audio to WAV using FFmpeg.
    Whisper prefers 16kHz mono WAV.
    """
    audio_path = tmp_dir / "audio.wav"

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-ar", "16000",       # 16kHz sample rate (Whisper requirement)
        "-ac", "1",           # mono
        "-vn",                # no video
        str(audio_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed:\n{result.stderr}")

    return audio_path


# ══════════════════════════════════════════════════════════════════════════
#  STEP 3 — TRANSCRIPTION (OpenAI Whisper)
# ══════════════════════════════════════════════════════════════════════════

def transcribe_audio(audio_path: Path) -> dict:
    """
    Transcribe audio using OpenAI Whisper (runs locally).
    Returns a dict with:
      - text: full transcript string
      - segments: [{start, end, text}]
      - words: [{word, start, end}]  (word-level timestamps)
    """
    model = whisper.load_model("base")   # options: tiny, base, small, medium, large
                                          # larger = more accurate, slower

    result = model.transcribe(
        str(audio_path),
        word_timestamps=True,             # gives us exact word timing
        fp16=False,                       # set True if you have a CUDA GPU
        language=None,                    # auto-detect language
    )

    # Flatten word-level timestamps across all segments
    words = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            words.append({
                "word":  w["word"].strip(),
                "start": round(w["start"], 3),
                "end":   round(w["end"], 3),
            })

    return {
        "text":     result["text"],
        "segments": result["segments"],
        "words":    words,
    }


def get_words_in_range(transcript: dict, start: float, end: float) -> list:
    """Return only the words that fall within [start, end] seconds."""
    return [
        w for w in transcript.get("words", [])
        if w["start"] >= start and w["end"] <= end
    ]


# ══════════════════════════════════════════════════════════════════════════
#  STEP 4 — HIGHLIGHT DETECTION (GPT-4)
# ══════════════════════════════════════════════════════════════════════════

HIGHLIGHT_SYSTEM_PROMPT = """
You are an expert video editor and viral content strategist.
Your job is to analyze video transcripts and find the most engaging moments
that would perform well as short-form social media clips.

Look for:
- Strong hooks or opening statements that grab attention
- Surprising facts, revelations, or plot twists
- Emotional peaks (excitement, humor, inspiration, controversy)
- Quotable, shareable statements
- Clear topic shifts that make natural clip boundaries
- Self-contained stories or explanations

Avoid:
- Moments that start mid-sentence with no context
- Overly technical jargon without explanation
- Long pauses or filler sections
"""

def find_highlights(transcript: dict, duration: int, max_clips: int) -> list:
    """
    Send the transcript to GPT-4 to find the best highlight moments.
    Returns a list of {start, end, title, reason, virality_score}.
    """
    # Truncate transcript to avoid token limits (~16k chars ≈ 4k tokens)
    text = transcript["text"][:16000]

    # Build a time-indexed version so GPT knows timestamps
    segments_text = "\n".join(
        f"[{seg['start']:.1f}s - {seg['end']:.1f}s] {seg['text'].strip()}"
        for seg in transcript["segments"][:200]   # first 200 segments
    )

    user_prompt = f"""
Find the {max_clips} most viral-worthy moments from this video transcript.
Each clip should be approximately {duration} seconds long.

Transcript with timestamps:
{segments_text}

Return ONLY a valid JSON array. Each object must have:
- "start": float (start time in seconds)
- "end": float (end time in seconds, start + ~{duration})
- "title": string (catchy 5-8 word title for the clip)
- "reason": string (1 sentence why this moment is engaging)
- "virality_score": integer 60-99 (predicted engagement potential)

Rules:
- Clips must not overlap
- Each clip must be self-contained and make sense on its own
- Vary the virality scores realistically
- Return exactly {max_clips} clips sorted by virality_score descending
"""

    response = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": HIGHLIGHT_SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.7,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    data = json.loads(raw)

    # Handle both {"clips": [...]} and plain [...] responses
    highlights = data if isinstance(data, list) else data.get("clips", list(data.values())[0])

    # Validate and clamp
    validated = []
    for h in highlights:
        start = float(h["start"])
        end   = float(h.get("end", start + duration))
        if end - start > duration + 10:
            end = start + duration        # enforce max duration
        validated.append({
            "start":         start,
            "end":           end,
            "title":         h.get("title", f"Highlight {len(validated)+1}"),
            "reason":        h.get("reason", ""),
            "virality_score": int(h.get("virality_score", 75)),
        })

    return validated


# ══════════════════════════════════════════════════════════════════════════
#  STEP 5 — CLIP PROCESSING (FFmpeg)
# ══════════════════════════════════════════════════════════════════════════

# Platform-specific output specs
PLATFORM_SPECS = {
    "tiktok":   {"w": 1080, "h": 1920, "fps": 30},
    "reels":    {"w": 1080, "h": 1920, "fps": 30},
    "shorts":   {"w": 1080, "h": 1920, "fps": 60},
    "linkedin": {"w": 1080, "h": 1350, "fps": 30},   # 4:5 ratio
}

def process_clip(video_path: Path, start: float, end: float, clip_index: int,
                 output_dir: Path, platform: str, words: list,
                 caption_style: str, tmp_dir: Path) -> Path:
    """
    Full clip processing:
      1. Cut the segment from the source video
      2. Crop & scale to vertical 9:16
      3. Generate SRT subtitle file
      4. Burn captions onto the video
      5. Export final MP4
    """
    spec = PLATFORM_SPECS.get(platform, PLATFORM_SPECS["tiktok"])
    clip_name = f"clip_{clip_index:02d}"
    raw_path    = tmp_dir / f"{clip_name}_raw.mp4"
    cropped_path= tmp_dir / f"{clip_name}_cropped.mp4"
    srt_path    = tmp_dir / f"{clip_name}.srt"
    final_path  = output_dir / f"{clip_name}.mp4"

    # ── 5a. Cut segment ───────────────────────────────────────────────────
    cut_cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-to", str(end),
        "-i", str(video_path),
        "-c:v", "libx264",
        "-c:a", "aac",
        "-preset", "fast",
        "-crf", "23",
        str(raw_path),
    ]
    _run_ffmpeg(cut_cmd, "cut segment")

    # ── 5b. Crop & scale to vertical ─────────────────────────────────────
    # Strategy: detect aspect ratio → pad or crop to target
    crop_filter = build_crop_filter(raw_path, spec["w"], spec["h"])

    crop_cmd = [
        "ffmpeg", "-y",
        "-i", str(raw_path),
        "-vf", crop_filter,
        "-r", str(spec["fps"]),
        "-c:v", "libx264",
        "-c:a", "aac",
        "-crf", "20",
        "-preset", "fast",
        str(cropped_path),
    ]
    _run_ffmpeg(crop_cmd, "crop & scale")

    # ── 5c. Generate SRT captions ─────────────────────────────────────────
    generate_srt(words, start, srt_path, style=caption_style)

    # ── 5d. Burn captions onto video ─────────────────────────────────────
    caption_filter = build_caption_filter(srt_path, caption_style, spec["h"])

    caption_cmd = [
        "ffmpeg", "-y",
        "-i", str(cropped_path),
        "-vf", caption_filter,
        "-c:v", "libx264",
        "-c:a", "copy",
        "-crf", "20",
        "-preset", "fast",
        str(final_path),
    ]
    _run_ffmpeg(caption_cmd, "burn captions")

    return final_path


def build_crop_filter(video_path: Path, target_w: int, target_h: int) -> str:
    """
    Build FFmpeg -vf filter to convert any aspect ratio to target vertical format.
    Uses smart center-crop: takes the widest vertical slice from the center.
    """
    # Get source dimensions via ffprobe
    probe = subprocess.run([
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams", str(video_path)
    ], capture_output=True, text=True)

    import json as _json
    info = _json.loads(probe.stdout)
    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    src_w = int(video_stream["width"])
    src_h = int(video_stream["height"])

    target_ratio = target_w / target_h       # e.g. 1080/1920 = 0.5625 (9:16)
    src_ratio    = src_w / src_h

    if src_ratio > target_ratio:
        # Source is wider than target → crop width
        crop_h = src_h
        crop_w = int(src_h * target_ratio)
        x_off  = (src_w - crop_w) // 2
        filter_str = (
            f"crop={crop_w}:{crop_h}:{x_off}:0,"
            f"scale={target_w}:{target_h}"
        )
    else:
        # Source is taller than target → crop height
        crop_w = src_w
        crop_h = int(src_w / target_ratio)
        y_off  = (src_h - crop_h) // 2
        filter_str = (
            f"crop={crop_w}:{crop_h}:0:{y_off},"
            f"scale={target_w}:{target_h}"
        )

    return filter_str


# ══════════════════════════════════════════════════════════════════════════
#  CAPTION GENERATION
# ══════════════════════════════════════════════════════════════════════════

def generate_srt(words: list, clip_start: float, srt_path: Path, style: str = "bold"):
    """
    Generate an SRT subtitle file from word-level timestamps.
    Groups words into short phrases (max 6 words or 3 seconds).
    Timestamps are relative to clip start (not the original video).
    """
    if not words:
        srt_path.write_text("")
        return

    lines = []
    current_words = []
    current_start = words[0]["start"]
    WORDS_PER_LINE = 6
    MAX_LINE_DURATION = 3.0  # seconds

    def flush(end_time):
        if not current_words:
            return
        text = " ".join(w["word"] for w in current_words).strip()
        lines.append({
            "start": current_words[0]["start"] - clip_start,
            "end":   end_time - clip_start,
            "text":  text,
        })

    for i, word in enumerate(words):
        current_words.append(word)
        next_word = words[i + 1] if i + 1 < len(words) else None

        should_flush = (
            len(current_words) >= WORDS_PER_LINE
            or (next_word and next_word["start"] - current_words[0]["start"] > MAX_LINE_DURATION)
            or next_word is None
        )

        if should_flush:
            end_t = word["end"]
            flush(end_t)
            current_words = []

    # Write SRT format
    srt_content = []
    for idx, line in enumerate(lines, 1):
        start_tc = _seconds_to_srt_time(max(0, line["start"]))
        end_tc   = _seconds_to_srt_time(max(0, line["end"]))
        text = line["text"]

        # Apply style formatting
        if style == "bold":
            text = f"<b>{text.upper()}</b>"
        elif style == "kinetic":
            text = f"<b><i>{text}</i></b>"
        # "minimal" → plain text

        srt_content.append(f"{idx}\n{start_tc} --> {end_tc}\n{text}\n")

    srt_path.write_text("\n".join(srt_content), encoding="utf-8")


def build_caption_filter(srt_path: Path, style: str, video_height: int) -> str:
    """
    Build FFmpeg subtitle filter string.
    Positions captions at bottom-third of frame (TikTok style).
    """
    font_size  = max(48, video_height // 22)   # scale with video height
    margin_v   = int(video_height * 0.15)       # 15% from bottom
    font_color = "white"
    outline    = "3"

    style_extra = ""
    if style == "bold":
        style_extra = f":force_style='Fontsize={font_size},Bold=1,PrimaryColour=&HFFFFFF,OutlineColour=&H000000,Outline={outline},MarginV={margin_v}'"
    elif style == "kinetic":
        style_extra = f":force_style='Fontsize={font_size},Bold=1,Italic=1,PrimaryColour=&H00FFFF,OutlineColour=&H000000,Outline={outline},MarginV={margin_v}'"
    else:  # minimal
        style_extra = f":force_style='Fontsize={int(font_size*0.8)},PrimaryColour=&HFFFFFF,OutlineColour=&H000000,Outline=2,MarginV={margin_v}'"

    srt_str = str(srt_path).replace("\\", "/").replace(":", "\\:")
    return f"subtitles='{srt_str}'{style_extra}"


# ══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════

def _seconds_to_srt_time(seconds: float) -> str:
    """Convert float seconds to SRT timecode: HH:MM:SS,mmm"""
    seconds = max(0, seconds)
    h  = int(seconds // 3600)
    m  = int((seconds % 3600) // 60)
    s  = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _run_ffmpeg(cmd: list, step_name: str):
    """Run an FFmpeg command, raise on failure with stderr output."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed at [{step_name}]:\n{result.stderr[-1000:]}")


def cleanup_temp(tmp_dir: Path):
    """Delete all temp files to save disk space."""
    import shutil
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
