import whisper
import torch
import sys
import os
import time

# -----------------------------
# Check Arguments
# -----------------------------
if len(sys.argv) < 2:
    print("Usage: python python_test.py <audio_file.wav>")
    sys.exit(1)

audio_path = sys.argv[1]

if not os.path.exists(audio_path):
    print(f"Error: File '{audio_path}' not found.")
    sys.exit(1)

# -----------------------------
# Device Setup
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

print("======================================")
print("Device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("⚠ Running on CPU (slow)")

print("======================================")

# -----------------------------
# Load Model
# -----------------------------
print("Loading Whisper large-v2 model...")
start_time = time.time()

model = whisper.load_model("large-v2", device=device)

print("Model loaded in {:.2f} seconds".format(time.time() - start_time))
print("======================================")

# -----------------------------
# Transcribe
# -----------------------------
print("Transcribing...")

start_time = time.time()

result = model.transcribe(
    audio_path,
    fp16=(device == "cuda"),   # Use FP16 only on GPU
    task="transcribe"          # Not translate
)

print("Done in {:.2f} seconds".format(time.time() - start_time))
print("======================================")

# -----------------------------
# Output
# -----------------------------
print("Detected language:", result["language"])
print("\n--- TRANSCRIPTION ---\n")
print(result["text"])
print("\n--------------------------------------")
