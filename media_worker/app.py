from pathlib import Path
from dotenv import load_dotenv
import os
import tempfile
import logging

from flask import Flask, jsonify, request

from media.downloader import download_video
from media.audio import extract_audio
from media.transcriber import transcribe_audio
from media.frames import extract_frames
from media.analyzer import analyze_frames
from media.brief_builder import (
    build_master_brief,
    serialize_brief
)

# Load the project's root .env.local file for local development.
# On Render, environment variables are supplied by the platform.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env.local")

app = Flask(__name__)

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

@app.route("/debug/youtube-status", methods=["GET"])
def youtube_status():
    url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    request = Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    try:
        with urlopen(request, timeout=20) as response:
            return {
                "youtube_http_status": response.status
            }, 200

    except HTTPError as exc:
        return {
            "youtube_http_status": exc.code
        }, 200

    except (URLError, TimeoutError) as exc:
        return {
            "error": str(exc)
        }, 500


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "content-alchemist-media-worker"
    }), 200


@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "message": "Content Alchemist Media Worker is running"
    }), 200


@app.route("/process", methods=["POST"])
def process_video():

    # Read the YouTube URL from the incoming JSON request.
    data = request.get_json(silent=True) or {}
    video_url = data.get("video_url")

    if not isinstance(video_url, str) or not video_url.strip():
        return jsonify({
            "status": "error",
            "message": "A valid video_url is required"
        }), 400

    video_url = video_url.strip()

    try:
        # TemporaryDirectory automatically removes downloaded
        # videos, audio files, and extracted frames after processing.
        with tempfile.TemporaryDirectory() as temp_dir:

            video_dir = os.path.join(temp_dir, "video")
            audio_dir = os.path.join(temp_dir, "audio")
            frames_dir = os.path.join(temp_dir, "frames")

            logger.info("Starting video processing")

            # STEP 1: Download the YouTube video.
            logger.info("Downloading video...")

            video_path = download_video(
                video_url,
                video_dir
            )

            # STEP 2: Extract audio using FFmpeg.
            logger.info("Extracting audio...")

            audio_path = extract_audio(
                video_path,
                audio_dir
            )

            # STEP 3: Transcribe audio using Groq Whisper.
            logger.info("Transcribing audio...")

            transcription = transcribe_audio(audio_path)

            # STEP 4: Extract representative video frames.
            logger.info("Extracting video frames...")

            frame_paths = extract_frames(
                video_path=video_path,
                output_dir=frames_dir,
                interval_seconds=10,
                scene_threshold=15.0,
                min_scene_gap=3
            )

            # STEP 5: Analyze extracted frames using Groq Vision.
            logger.info("Analyzing video frames...")

            visual_analysis = analyze_frames(
                frame_paths=frame_paths,
                batch_size=3,
                max_frames=3
            )

            # STEP 6: Combine audio and visual information.
            logger.info("Building master brief...")

            brief = build_master_brief(
                video_url=video_url,
                transcription=transcription,
                visual_analysis=visual_analysis
            )

            logger.info("Video processing completed successfully")

            return jsonify({
                "status": "success",
                "brief": brief
            }), 200

    except Exception:
        # Keep detailed errors in server logs.
        # Do not expose internal paths or credentials to API clients.
        logger.exception("Video processing failed")

        return jsonify({
            "status": "error",
            "message": "Video processing failed. Check worker logs."
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port, debug=False)
