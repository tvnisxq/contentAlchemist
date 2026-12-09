"""
Content Alchemist - Vercel-ready backend.

Architecture:
- Vercel handles API requests and orchestration.
- Render media worker downloads YouTube videos using yt-dlp.
- FFmpeg extracts audio.
- Groq Whisper transcribes audio.
- OpenCV extracts representative video frames.
- Groq Vision analyzes selected frames.
- The resulting master brief is passed to three parallel
  Groq-powered text generation agents.
- Temporary media files are deleted after processing.
"""

import json
import os
import re
import time
import urllib.parse
import urllib.request
from providers.factory import get_provider
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, jsonify, request, send_from_directory


try:  # local development convenience only
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_DIR = os.path.join(BASE_DIR, "public")


app = Flask(__name__)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
YT_ID_RE = re.compile(
    r"(?:youtu\.be/|youtube\.com/(?:watch\?(?:[^#]*&)?v=|embed/|shorts/|live/))"
    r"([A-Za-z0-9_-]{11})"
)


def extract_video_id(url: str):
    match = YT_ID_RE.search(url or "")
    return match.group(1) if match else None


def fetch_title(watch_url: str):
    """Video title via YouTube's public oEmbed endpoint (no API key needed)."""
    try:
        query = urllib.parse.urlencode({"url": watch_url, "format": "json"})
        with urllib.request.urlopen(
            f"https://www.youtube.com/oembed?{query}", timeout=8
        ) as resp:
            return json.loads(resp.read().decode("utf-8")).get("title")
    except Exception:
        return None


def best_thumbnail(video_id: str) -> str:
    """Highest-resolution thumbnail that actually exists for this video."""
    for name in ("maxresdefault", "hqdefault"):
        url = f"https://img.youtube.com/vi/{video_id}/{name}.jpg"
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    return url
        except Exception:
            continue
    return f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"


def clean_and_parse_json(text: str):
    """Parse JSON from model output, tolerating markdown fences."""
    candidates = [text]
    stripped = re.sub(r"```(?:json)?\s*", "", text or "").strip()
    candidates.append(stripped)
    start, end = stripped.find("{"), stripped.rfind("}") + 1
    if start != -1 and end > start:
        candidates.append(stripped[start:end])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            continue
    return {
        "title": None,
        "summary": "Summary generation failed.",
        "visual_description": "Standard professional video style.",
        "hooks": ["Check this out", "Must watch", "Link in bio"],
    }


def clean_text_output(text: str) -> str:
    """Strip a wrapping ``` fence if the model added one."""
    text = (text or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\n", "", text)
    text = re.sub(r"\n```$", "", text)
    return text.strip()


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def build_brief(watch_url: str):
    worker_url = os.environ.get("MEDIA_WORKER_URL")

    if not worker_url:
        raise RuntimeError("MEDIA_WORKER_URL is not configured")

    endpoint = f"{worker_url.rstrip('/')}/process"

    payload = json.dumps({
        "video_url": watch_url
    }).encode("utf-8")

    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=240) as response:
            result = json.loads(response.read().decode("utf-8"))

    except Exception as exc:
        app.logger.exception("Media worker request failed")
        raise RuntimeError(f"Media worker request failed: {exc}") from exc

    if result.get("status") != "success" or "brief" not in result:
        raise RuntimeError("Media worker returned an invalid response")

    return result["brief"]

def run_text_worker(provider, agent_name, task, brief_str, style_dna):
    prompt = f"""
    Role: {agent_name} Agent.

    CONTEXT:
    {brief_str}

    TASK:
    {task}

    ---
    STYLE & TONE INSTRUCTIONS (STYLE DNA):
    You must adopt the following persona/style guidelines exactly: "{style_dna}"

    NEGATIVE CONSTRAINTS (CRITICAL):
    1. Do NOT write meta-commentary like "Here is the blog post" or "The blog would include...".
    2. Do NOT use placeholders. Write the ACTUAL complete content.
    3. Do NOT describe images. Just write the text.
    4. Do NOT say "The blog post would describe...". Just DESCRIBE it.
    5. Output ONLY the final content in Markdown.
    ---
    """
    try:
        return {
            "type": agent_name,
            "content": clean_text_output(provider.generate_text(prompt)),
        }
    except Exception as exc:  # one failed agent shouldn't discard the others
        return {
            "type": agent_name,
            "content": f"⚠️ {agent_name} generation failed: {exc}",
        }


SOCIAL_TASK = """
1. Write a DETAILED, LONG-FORM LinkedIn post (300+ words). Use storytelling, short paragraphs, and professional insights.
2. Write a DETAILED Twitter Thread (10+ tweets). Break down the core concepts step-by-step.
Separate the two with a horizontal rule (---).
"""

TEXT_TASKS = [
    ("Blog", "Write a structured blog post (Markdown)."),
    ("Social", SOCIAL_TASK),
    ("Newsletter", "Write a concise newsletter summary with a CTA."),
]


def orchestrate(str, video_url: str, style_dna: str):

    # Extract the YouTube video ID from the supplied URL.
    video_id = extract_video_id(video_url)

    if not video_id:
        raise ValueError("That doesn't look like a valid YouTube URL.")

    # Reconstruct a standardized YouTube URL.
    watch_url = f"https://www.youtube.com/watch?v={video_id}"

    # ---------------------------------------------------------
    # RENDER MEDIA WORKER: Handles video ingestion and analysis
    # ---------------------------------------------------------

    # logging here
    app.logger.info("Starting Render media worker analysis")

    # Generate the master brief from the YouTube video.
    brief = build_brief(watch_url)

    # logging here
    app.logger.info("Render media worker analysis completed")


    # Fetch the video title, falling back to the title from the brief.
    title = fetch_title(watch_url) or brief.get("title") or "Untitled video"

    # Convert the brief into JSON text for the writer agents.
    brief_str = json.dumps(brief)

    # logging here
    app.logger.info("Initializing Groq provider") # logging here

    # ---------------------------------------------------------
    # GROQ: Responsible for text generation.
    # ---------------------------------------------------------

    # Factory creates the configured provider.
    provider = get_provider()

    # logging here
    app.logger.info("Starting Groq writer agents")

    # Run all three writer agents concurrently.
    with ThreadPoolExecutor(max_workers=3) as pool:

        futures = [
            # Pass the configured Groq provider to the writer agent.
            pool.submit(
                run_text_worker,
                provider,
                name,
                task,
                brief_str,
                style_dna
            )
            for name, task in TEXT_TASKS
        ]

        # Collect the results from all three agents.
        text_results = [f.result() for f in futures]

    # ---------------------------------------------------------
    # EXISTING IMAGE AND RESPONSE LOGIC: Unchanged.
    # ---------------------------------------------------------

    thumbnail = best_thumbnail(video_id)

    image_result = {
        "type": "Image",
        "path": thumbnail,
        "url": thumbnail
    }

    frames = [
        {
            "url": f"https://img.youtube.com/vi/{video_id}/hq{i}.jpg",
            "timestamp": f"Preview {i}",
        }
        for i in (1, 2, 3)
    ]

    return {
        "meta": {
            "title": title,
            "brief": brief,
            "frames": frames
        },
        "results": text_results + [image_result],
    }

# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def home():
    # On Vercel, public/index.html is served by the CDN before Flask is hit;
    # this route is for running locally with `python app.py`.
    return send_from_directory(PUBLIC_DIR, "index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "provider": os.getenv("LLM_PROVIDER", "groq"),
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    })

@app.route("/analyze", methods=["POST"])
def analyze_video():
    data = request.get_json(silent=True) or {}

    video_url = (data.get("url") or "").strip()
    style_dna = data.get("style_dna") or "Neutral and professional"

    if not video_url:
        return jsonify({"error": "No URL provided"}), 400

    try:
        result = orchestrate(video_url, style_dna)
        return jsonify(result), 200

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception:
        app.logger.exception("Video analysis failed")

        return jsonify({
            "error": "Video analysis failed. Please try again."
        }), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
