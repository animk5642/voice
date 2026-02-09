import sounddevice as sd
import soundfile as sf
import whisper
import tempfile
import os
import warnings
import sys
import select

warnings.filterwarnings("ignore", category=UserWarning, module="whisper")

SAMPLE_RATE = 16000
CHUNK_SECONDS = 2.0
MODEL_NAME = "medium.en"

def record_chunk():
    audio = sd.rec(
        int(CHUNK_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()

    f = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(f.name, audio, SAMPLE_RATE)
    return f.name

def key_pressed():
    return select.select([sys.stdin], [], [], 0)[0]

def main():
    print("🧠 Loading Whisper medium.en (CPU)...")
    model = whisper.load_model(MODEL_NAME, device="cpu")

    print("\n🎙 Live subtitles started (press 'q' to stop)\n")

    try:
        while True:
            # check quit key (non-blocking)
            if key_pressed():
                if sys.stdin.read(1).lower() == "q":
                    break

            wav = record_chunk()

            result = model.transcribe(
                wav,
                language="en",
                fp16=False,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                verbose=False
            )

            text = result["text"].strip()
            if text:
                # overwrite line like subtitles
                print(f"\r🗣️ {text}          ", end="", flush=True)

            os.remove(wav)

    except KeyboardInterrupt:
        pass

    print("\n\n🛑 Transcription stopped")

if __name__ == "__main__":
    main()
