import tempfile
from pathlib import Path


from media_worker.media.downloader import download_video
from media_worker.media.frames import extract_frames

VIDEO_URL = "https://youtu.be/CPk8pffKV64"

def main():
    with tempfile.TemporaryDirectory() as temp_dir:
        print("1. Downloading video....")

        video_dir = Path(temp_dir) / "video"
        video_path = download_video(VIDEO_URL, str(video_dir))


        print("\n2. Extracting frames...")

        frames_dir = Path(temp_dir) / "frames"

        frames = extract_frames(
            video_path=video_path,
            output_dir=str(frames_dir),
            interval_seconds=10,
            scene_threshold=15.0,
            min_scene_gap=3
        )
        

        print("\n=========== FRAME EXTRACTION RESULT =============")
        print(f"Total frames: {len(frames)}")

        for frame in frames[:5]:
            print(f"Saved: {frame}")

        print("\nFrame extraction integration test passed!")

if __name__ == "__main__":
    main()
