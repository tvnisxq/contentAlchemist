import json


class BriefGenerationError(Exception):
    """Raised when master brief generation fails."""
    pass


def build_master_brief(
    video_url: str,
    transcription: dict,
    visual_analysis: list[dict]
) -> dict:

    if not transcription.get("text"):
        raise BriefGenerationError("Transcript is empty")

    if not visual_analysis:
        raise BriefGenerationError("Visual analysis is empty")

    # Combine audio and visual information into one structure.
    brief = {
        "source_url": video_url,
        "metadata": {
            "language": transcription.get("language"),
            "duration_seconds": transcription.get("duration")
        },
        "transcript": {
            "full_text": transcription["text"],
            "segments": transcription.get("segments", [])
        },
        "visual_analysis": visual_analysis,
        "content_summary": {
            "key_topics": [],
            "important_concepts": [],
            "visual_highlights": []
        }
    }

    return brief


def serialize_brief(brief: dict) -> str:
    """Convert the master brief into JSON for LLM consumption."""
    try:
        return json.dumps(brief, indent=2, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise BriefGenerationError(
            f"Could not serialize master brief: {exc}"
        ) from exc
