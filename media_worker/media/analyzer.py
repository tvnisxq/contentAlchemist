import base64
import json
import os
import re
import time
from pathlib import Path

from groq import Groq


class VisualAnalysisError(Exception):
    """Raised when visual analysis fails."""
    pass


def get_timestamp(frame_path: Path) -> float:
    """Extract timestamp from filenames such as frame_10.00s.jpg."""

    match = re.search(r"frame_(\d+(?:\.\d+)?)s", frame_path.name)

    if not match:
        return 0.0

    return float(match.group(1))


def encode_image(image_path: Path) -> str:
    """Convert a local image into a base64 string for the API."""

    with image_path.open("rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def analyze_frames(
    frame_paths: list[str],
    batch_size: int = 3,
    max_frames: int | None = None
) -> list[dict]:

    # --------------------------------------------------
    # 1. Validate configuration and input
    # --------------------------------------------------

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise VisualAnalysisError(
            "GROQ_API_KEY environment variable is not configured"
        )

    if batch_size < 1 or batch_size > 3:
        raise ValueError(
            "batch_size must be between 1 and 3"
        )

    if not frame_paths:
        raise ValueError(
            "No frames provided for analysis"
        )

    # --------------------------------------------------
    # 2. Sort frames chronologically
    # --------------------------------------------------

    paths = sorted(
        [Path(path).resolve() for path in frame_paths],
        key=get_timestamp
    )

    # --------------------------------------------------
    # 3. Select representative frames
    # --------------------------------------------------

    if max_frames is not None:

        if max_frames < 1:
            raise ValueError("max_frames must be at least 1")

        if len(paths) > max_frames:

            if max_frames == 1:
                paths = [paths[len(paths) // 2]]

            else:
                indexes = [
                    round(
                        i * (len(paths) - 1) / (max_frames - 1)
                    )
                    for i in range(max_frames)
                ]

                paths = [paths[i] for i in indexes]

    # Verify that all selected files exist.
    for path in paths:

        if not path.is_file():
            raise FileNotFoundError(
                f"Frame not found: {path}"
            )

    # --------------------------------------------------
    # 4. Initialize Groq client
    # --------------------------------------------------

    client = Groq(api_key=api_key)

    model = os.getenv(
        "GROQ_VISION_MODEL",
        "qwen/qwen3.8-27b"
    )

    all_analyses = []

    # --------------------------------------------------
    # 5. Process frames in batches
    # --------------------------------------------------

    for batch_number, start in enumerate(
        range(0, len(paths), batch_size),
        start=1
    ):

        batch = paths[start:start + batch_size]

        print(
            f"Analyzing batch {batch_number}: "
            f"{len(batch)} frame(s)"
        )

        # Prepare the prompt.
        content = [
            {
                "type": "text",
                "text": """
Analyze these video frames in chronological order.

For every frame, identify:

1. Important objects and people.
2. What is visually happening.
3. Any visible text, code, or diagrams.
4. Relevant visual context.
5. Whether the frame appears to be part of a
   presentation, tutorial, demonstration, or another scene.

Do not invent details that are not visible.

Return valid JSON in this format:

{
    "frames": [
        {
            "timestamp": 0.0,
            "description": "Detailed visual description",
            "visible_text": [],
            "scene_type": "tutorial"
        }
    ]
}

IMPORTANT:
- Return exactly one result for every supplied image.
- Never skip an image.
- Copy the exact timestamp supplied with each image.
- Do not merge multiple frames into one result.
"""
            }
        ]

        # Attach images and their timestamps.
        for frame_path in batch:

            timestamp = get_timestamp(frame_path)

            image_data = encode_image(frame_path)

            content.append({
                "type": "text",
                "text": f"Frame timestamp: {timestamp:.2f} seconds"
            })

            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{image_data}"
                }
            })

        # --------------------------------------------------
        # 6. Send request to Groq Vision
        # --------------------------------------------------

        try:

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": content
                    }
                ],
                response_format={
                    "type": "json_object"
                },
                temperature=0.2,
                max_completion_tokens=512
            )

            response_content = response.choices[0].message.content

            if not response_content:
                raise VisualAnalysisError(
                    f"Empty response from vision model in batch {batch_number}"
                )

            result = json.loads(response_content)

            batch_results = result.get("frames", [])

            if not isinstance(batch_results, list):
                raise VisualAnalysisError(
                    "Vision model returned an invalid frames structure"
                )

            # Map valid results by timestamp.
            results_by_timestamp = {}

            for item in batch_results:

                if not isinstance(item, dict):
                    continue

                try:
                    timestamp = round(float(item["timestamp"]), 2)
                except (KeyError, TypeError, ValueError):
                    continue

                results_by_timestamp[timestamp] = item

            # Preserve one output entry for every requested frame.
            for frame_path in batch:

                timestamp = round(
                    get_timestamp(frame_path),
                    2
                )

                analysis = results_by_timestamp.get(timestamp)

                if analysis is not None:

                    all_analyses.append(analysis)

                else:

                    print(
                        f"Warning: Missing description for "
                        f"frame at {timestamp:.2f}s"
                    )

                    all_analyses.append({
                        "timestamp": timestamp,
                        "description": "Visual description unavailable.",
                        "visible_text": [],
                        "scene_type": "unknown"
                    })

        except VisualAnalysisError:
            raise

        except Exception as exc:

            raise VisualAnalysisError(
                f"Vision analysis failed in batch "
                f"{batch_number}: {exc}"
            ) from exc

        # Small pause between requests to reduce burst pressure.
        # This does not guarantee compliance with account rate limits.
        if start + batch_size < len(paths):
            time.sleep(2)

    # --------------------------------------------------
    # 7. Return complete visual analysis
    # --------------------------------------------------

    all_analyses.sort(
        key=lambda item: item["timestamp"]
    )

    print(
        f"Visual analysis completed: "
        f"{len(all_analyses)} frames"
    )

    return all_analyses
