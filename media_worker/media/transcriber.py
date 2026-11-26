"""
Audio transcription module.

Uses Groq's Whisper model to convert extracted audio into text.

Responsibilities:
1. Validate the audio file.
2. Retrieve the Groq API key securely.
3. Send audio to Groq Whisper.
4. Request segment-level timestamps.
5. Return a structured transcript.
"""

import os
from pathlib import Path

from groq import Groq


class TranscriptionError(Exception):
    """Raised when audio transcription fails."""
    pass


def transcribe_audio(
    audio_path: str,
    model: str = "whisper-large-v3-turbo"
) -> dict:
    """
    Transcribe an audio file using Groq Whisper.

    Args:
        audio_path: Path to the extracted audio file.
        model: Groq transcription model to use.

    Returns:
        Dictionary containing transcript text, language,
        duration, and timestamped segments.
    """

    # Step 1: Convert the supplied path into an absolute path.
    audio_file_path = Path(audio_path).resolve()

    # Step 2: Ensure the audio file exists and is not empty.
    if not audio_file_path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {audio_file_path}"
        )

    if audio_file_path.stat().st_size == 0:
        raise ValueError("Audio file is empty.")

    # Step 3: Retrieve the API key from the environment.
    # Never hardcode API keys in source code.
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise TranscriptionError(
            "GROQ_API_KEY environment variable is not configured."
        )

    try:
        # Step 4: Initialize the Groq client.
        client = Groq(api_key=api_key)

        # Step 5: Open the audio file in binary mode.
        with audio_file_path.open("rb") as audio_file:

            # Step 6: Send the audio to Groq Whisper.
            # verbose_json gives us metadata and timestamped segments.
            transcription = client.audio.transcriptions.create(
                file=audio_file,
                model=model,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )

        # Step 7: Convert the SDK response into a normal dictionary.
        segments = []

        for segment in transcription.segments or []:
            segments.append({
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"],
            })

        return {
            "text": transcription.text,
            "language": transcription.language,
            "duration": transcription.duration,
            "segments": segments,
        }

    except TranscriptionError:
        raise

    except Exception as exc:
        # Preserve the original exception for debugging.
        raise TranscriptionError(
            f"Groq transcription failed: {exc}"
        ) from exc
