import tempfile
from pathlib import Path

from dotenv import load_dotenv

from media_worker.media.downloader import download_video
from media_worker.media.audio import extract_audio
from media_worker.media.transcriber import transcribe_audio


# Load local environment variables for development.
# In Render, the environment variable is configured in the dashboard.
load_dotenv(".env.local")

VIDEO_URL = "https://youtu.be/CPk8pffKV64"


def main():

    # TemporaryDirectory automatically deletes downloaded files
    # and extracted audio when the test finishes.
    with tempfile.TemporaryDirectory() as temp_dir:

        video_dir = Path(temp_dir) / "video"
        audio_dir = Path(temp_dir) / "audio"

        print("\n1. Downloading YouTube video...")

        video_path = download_video(
            VIDEO_URL,
            str(video_dir)
        )

        print("\n2. Extracting audio...")

        audio_path = extract_audio(
            video_path,
            str(audio_dir)
        )

        print("\n3. Transcribing audio with Groq Whisper...")

        result = transcribe_audio(audio_path)

        # Basic response validation.
        assert result["text"], "Transcript is empty."
        assert isinstance(result["segments"], list)

        print("\n========== TRANSCRIPTION RESULT ==========")

        print("\nLanguage:", result["language"])
        print("Duration:", result["duration"], "seconds")

        print("\nTranscript:")
        print(result["text"])

        print("\nFirst 5 timestamped segments:")

        for segment in result["segments"][:5]:
            print(
                f"[{segment['start']:.2f}s - "
                f"{segment['end']:.2f}s] "
                f"{segment['text']}"
            )

        print("\n==========================================")
        print("Transcription integration test passed!")


if __name__ == "__main__":
    main()
