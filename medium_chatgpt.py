import sounddevice as sd
import soundfile as sf
import numpy as np
import whisper
import tempfile
import os
import torch

# ================= CONFIG =================
DURATION = 8            # seconds
SAMPLE_RATE = 16000
MODEL_NAME = "medium.en"
# =========================================

def record_audio():
    print("🎙 Recording...")
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(tmp.name, audio, SAMPLE_RATE)
    return tmp.name

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")

    print(f"🧠 Loading Whisper model: {MODEL_NAME}")
    model = whisper.load_model(MODEL_NAME, device=device)

    wav_path = record_audio()

    print("📝 Transcribing...")
    result = model.transcribe(
        wav_path,
        language="en",
        fp16=(device == "cuda")
    )

    print("\n--- TRANSCRIPTION ---\n")
    print(result["text"].strip())
    print("\n---------------------")

    os.remove(wav_path)

if __name__ == "__main__":
    main()

