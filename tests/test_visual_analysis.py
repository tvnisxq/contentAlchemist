import json
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from media_worker.media.downloader import download_video
from media_worker.media.frames import extract_frames
from media_worker.media.analyzer import analyze_frames


VIDEO_URL = "https://youtu.be/CPk8pffKV64"


def main():
    load_dotenv(".env.local")

    with tempfile.TemporaryDirectory() as temp_dir:

        print("1. Downloading video...")

        video_path = download_video(
            VIDEO_URL,
            str(Path(temp_dir) / "video")
        )

        print("\n2. Extracting frames...")

        frames = extract_frames(
            video_path=video_path,
            output_dir=str(Path(temp_dir) / "frames"),
            interval_seconds=10,
            scene_threshold=15.0,
            min_scene_gap=3
        )

        print(f"\nExtracted {len(frames)} frames.")

        print("\n3. Analyzing first 3 frames with Groq Vision...")

        # Start with only 3 frames to verify the API integration.
        # Remove max_frames=3 later to analyze the complete video.
        results = analyze_frames(
            frame_paths=frames,
            batch_size=3,
            max_frames=3
        )

        print("\n========== VISUAL ANALYSIS ==========")

        print(json.dumps(results, indent=4))

        print("\nVisual analysis integration test passed!")


if __name__ == "__main__":
    main()
