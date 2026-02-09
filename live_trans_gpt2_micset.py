import sys
sys.stdout.reconfigure(encoding="utf-8")

import sounddevice as sd
import numpy as np
import requests
import queue
import threading
import time
import tempfile
import wave
import os
import signal

# =====================================
# CONFIGURATION
# =====================================

SERVER_URL = "http://192.168.200.75:8000/transcribe"
SAMPLE_RATE = 16000
CHUNK_DURATION = 6  # seconds
CHANNELS = 1
BLOCKSIZE = 1024

audio_queue = queue.Queue()
running = True


# =====================================
# FORCE WIRED MIC AS DEFAULT
# =====================================

def set_default_wired_mic():
    print("🔎 Detecting wired microphone...")

    sources = os.popen("pactl list sources short").read()

    for line in sources.split("\n"):
        if "alsa_input" in line and "monitor" not in line:
            source_name = line.split()[1]
            os.system(f"pactl set-default-source {source_name}")
            print(f"✅ Using source: {source_name}")
            return

    print("⚠ Wired mic not found. Using system default.")


# =====================================
# AUDIO CALLBACK
# =====================================

def audio_callback(indata, frames, time_info, status):
    if status:
        print("Audio status:", status)
    audio_queue.put(indata.copy())


# =====================================
# SAVE AUDIO TO TEMP WAV
# =====================================

def save_wav(data):
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")

    audio_int16 = np.clip(data, -1.0, 1.0)
    audio_int16 = (audio_int16 * 32767).astype(np.int16)

    with wave.open(temp_file.name, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())

    return temp_file.name


# =====================================
# SEND TO SERVER
# =====================================

def send_audio_to_server(audio_data):
    file_path = save_wav(audio_data)

    try:
        with open(file_path, "rb") as f:
            files = {"file": ("audio.wav", f, "audio/wav")}
            response = requests.post(SERVER_URL, files=files, timeout=60)

        if response.status_code == 200:
            result = response.json()
            text = result.get("text", "").strip()
            lang = result.get("language", "")

            if text:
                print(f"\n📝 ({lang}) {text}")

        else:
            print("❌ Server error:", response.status_code)

    except Exception as e:
        print("❌ Connection error:", e)

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


# =====================================
# PROCESS AUDIO BUFFER
# =====================================

def process_audio():
    buffer = np.empty((0, CHANNELS), dtype=np.float32)

    while running:
        try:
            data = audio_queue.get(timeout=1)
            buffer = np.append(buffer, data, axis=0)

            if len(buffer) >= SAMPLE_RATE * CHUNK_DURATION:
                chunk = buffer[:SAMPLE_RATE * CHUNK_DURATION]
                buffer = buffer[SAMPLE_RATE * CHUNK_DURATION:]

                send_audio_to_server(chunk)

        except queue.Empty:
            continue


# =====================================
# CLEAN EXIT
# =====================================

def signal_handler(sig, frame):
    global running
    print("\n🛑 Stopping live transcription...")
    running = False
    time.sleep(1)
    sys.exit(0)


signal.signal(signal.SIGINT, signal_handler)


# =====================================
# MAIN
# =====================================

def main():
    global running

    set_default_wired_mic()

    print("\n🎙 Live transcription started (Wired Mic)")
    print("Press Ctrl+C to stop\n")

    worker = threading.Thread(target=process_audio, daemon=True)
    worker.start()

    try:
        with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                device=None,
                blocksize=BLOCKSIZE,
                callback=audio_callback):

            while running:
                time.sleep(0.1)

    except Exception as e:
        print("❌ Audio error:", e)


if __name__ == "__main__":
    main()
