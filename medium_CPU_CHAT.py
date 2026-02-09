import sounddevice as sd
import soundfile as sf
import whisper
import tempfile
import os

# ===== CONFIG =====
DURATION = 8          # seconds
SAMPLE_RATE = 16000
MODEL_NAME = "medium.en"
# ==================

def record_audio():
    print("🎙 Recording...")
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()

    f = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(f.name, audio, SAMPLE_RATE)
    return f.name

def main():
    print("🧠 Loading Whisper model (medium.en) on CPU...")
    model = whisper.load_model(MODEL_NAME, device="cpu")

    wav_path = record_audio()

    print("📝 Transcribing...")
    result = model.transcribe(
        wav_path,
        language="en",
        fp16=False
    )

    print("\n--- TRANSCRIPTION ---\n")
    print(result["text"].strip())
    print("\n---------------------")

    os.remove(wav_path)

if __name__ == "__main__":
    main()
