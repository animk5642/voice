import sounddevice as sd
import numpy as np
import requests
import tempfile
import soundfile as sf
import sys

HPC_URL = "http://192.168.200.75:8000/transcribe"  # change if needed
SAMPLE_RATE = 16000
CHUNK_DURATION = 3  # seconds per chunk

# -----------------------------
# List Input Devices
# -----------------------------
print("Available Input Devices:")
devices = sd.query_devices()

input_devices = []
for i, d in enumerate(devices):
    if d['max_input_channels'] > 0:
        print(f"{i}: {d['name']}")
        input_devices.append(i)

device_index = int(input("Select device index: "))
sd.default.device = device_index

print("\n🎙 Live transcription started (Press Ctrl+C to stop)\n")

try:
    while True:
        print("Recording chunk...")
        recording = sd.rec(int(SAMPLE_RATE * CHUNK_DURATION),
                           samplerate=SAMPLE_RATE,
                           channels=1,
                           dtype='float32')
        sd.wait()

        # Save temporary WAV
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, recording, SAMPLE_RATE)
            audio_path = f.name

        # Send to HPC
        with open(audio_path, "rb") as audio_file:
            files = {"file": ("audio.wav", audio_file, "audio/wav")}
            response = requests.post(HPC_URL, files=files)

        if response.status_code == 200:
            text = response.json().get("text", "").strip()
            if text:
                print("🗣️", text)
        else:
            print("Error:", response.status_code)

except KeyboardInterrupt:
    print("\nStopped.")
