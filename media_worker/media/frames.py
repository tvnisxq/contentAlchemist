import cv2
import os
from pathlib import Path


class FrameExtractionError(Exception):
    """Raised when video frame extraction fails."""
    pass


def extract_frames(
    video_path: str,
    output_dir: str,
    interval_seconds: int = 10,
    scene_threshold: float = 30.0,
    min_scene_gap: int = 3
) -> list[str]:

    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()

    # Validate input.
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be greater than zero")

    if min_scene_gap < 0:
        raise ValueError("min_scene_gap cannot be negative")

    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise FrameExtractionError("Unable to open video file")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total_frames <= 0:
        capture.release()
        raise FrameExtractionError("Invalid video metadata")

    duration = total_frames / fps

    extracted_frames = []
    selected_timestamps = []

    previous_gray = None
    last_selected_time = -min_scene_gap

    frame_number = 0
    next_interval_time = 0.0

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            current_time = frame_number / fps

            # Convert frame to grayscale and resize it.
            # This reduces computation during scene detection.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (320, 180))

            # Fixed-interval sampling.
            fixed_interval = current_time >= next_interval_time

            # Scene-change detection.
            scene_changed = False

            if previous_gray is not None:
                difference = cv2.absdiff(previous_gray, gray)

                # Mean pixel difference measures visual change.
                change_score = difference.mean()

                scene_changed = (
                    change_score >= scene_threshold
                    and current_time - last_selected_time >= min_scene_gap
                )

            # Save if either sampling strategy selects this frame.
            if fixed_interval or scene_changed:

                frame_name = f"frame_{current_time:.2f}s.jpg"
                frame_path = output_dir / frame_name

                saved = cv2.imwrite(
                    str(frame_path),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 85]
                )

                if saved:
                    extracted_frames.append(str(frame_path))
                    selected_timestamps.append(current_time)
                    last_selected_time = current_time

                # Advance the fixed sampling schedule.
                if fixed_interval:
                    while next_interval_time <= current_time:
                        next_interval_time += interval_seconds

            previous_gray = gray
            frame_number += 1

    except Exception as exc:
        raise FrameExtractionError(
            f"Frame extraction failed: {exc}"
        ) from exc

    finally:
        capture.release()

    if not extracted_frames:
        raise FrameExtractionError("No frames were extracted")

    print(f"Video duration: {duration:.2f} seconds")
    print(f"Total frames processed: {frame_number}")
    print(f"Frames extracted: {len(extracted_frames)}")

    return extracted_frames
