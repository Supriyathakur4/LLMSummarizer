# audio_tools.py

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import whisper

# Use tiny model (fast + lightweight)
model = whisper.load_model("tiny")

def transcribe_audio(file_path):
    """Convert speech from audio file into text using Whisper."""
    try:
        result = model.transcribe(file_path)
        return result["text"]
    except Exception as e:
        return f"❌ Error transcribing audio: {e}"

