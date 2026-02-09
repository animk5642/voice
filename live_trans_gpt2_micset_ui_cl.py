import sounddevice as sd
import numpy as np
import requests
import queue
import threading
import time
import tempfile
import wave
import os
import tkinter as tk
from tkinter.scrolledtext import ScrolledText
from scipy import signal  # Add this for audio filtering

# =========================
# CONFIG
# =========================

SERVER_URL = "http://192.168.200.75:8000/transcribe"
SAMPLE_RATE = 16000
CHUNK_DURATION = 5  # Try 3-4 seconds for more responsive transcription
CHANNELS = 1

audio_queue = queue.Queue()
text_queue = queue.Queue()
running = True


# =========================
# SET WIRED MIC DEFAULT
# =========================

def set_wired_mic():
    sources = os.popen("pactl list sources short").read()
    
    for line in sources.split("\n"):
        if "alsa_input" in line and "monitor" not in line:
            source = line.split()[1]
            os.system(f"pactl set-default-source {source}")
            print("Using:", source)
            return


# =========================
# AUDIO PREPROCESSING
# =========================

def preprocess_audio(audio_data):
    """Apply noise reduction and normalization"""
    # Normalize audio
    audio_data = audio_data / (np.max(np.abs(audio_data)) + 1e-8)
    
    # Apply high-pass filter to remove low-frequency noise
    sos = signal.butter(10, 100, 'hp', fs=SAMPLE_RATE, output='sos')
    audio_data = signal.sosfilt(sos, audio_data.flatten())
    
    return audio_data.reshape(-1, 1)


# =========================
# AUDIO CALLBACK
# =========================

def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())


# =========================
# SAVE WAV
# =========================

def save_wav(data):
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    
    with wave.open(temp.name, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes((data * 32767).astype(np.int16))
    
    return temp.name


# =========================
# SEND TO SERVER
# =========================

def send_audio(audio_data):
    # Preprocess audio
    audio_data = preprocess_audio(audio_data)
    
    path = save_wav(audio_data)
    
    try:
        with open(path, "rb") as f:
            files = {"file": ("audio.wav", f, "audio/wav")}
            response = requests.post(SERVER_URL, files=files, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                text = result.get("text", "").strip()
                lang = result.get("language", "")
                detected = result.get("detected_language", "")
                
                if text:
                    # Show both detected and forced language
                    display = f"\n[{lang}|detected:{detected}] {text}\n"
                    text_queue.put(display)
                    
                    # Alert if Tamil is detected
                    if detected == "ta":
                        text_queue.put("⚠️ WARNING: Tamil detected instead of Malayalam!\n")
            else:
                print(f"Error: {response.status_code}")
                
    except Exception as e:
        print(f"Error sending audio: {e}")
    finally:
        os.remove(path)


# =========================
# PROCESS AUDIO
# =========================

def process_audio():
    buffer = np.empty((0, 1), dtype=np.float32)
    
    while running:
        try:
            data = audio_queue.get(timeout=1)
            buffer = np.append(buffer, data, axis=0)
            
            if len(buffer) >= SAMPLE_RATE * CHUNK_DURATION:
                chunk = buffer[:SAMPLE_RATE * CHUNK_DURATION]
                buffer = buffer[SAMPLE_RATE * CHUNK_DURATION:]
                
                # Check if audio has sufficient volume
                rms = np.sqrt(np.mean(chunk**2))
                if rms > 0.01:  # Threshold to avoid processing silence
                    send_audio(chunk)
                
        except queue.Empty:
            continue


# =========================
# UPDATE UI SAFELY
# =========================

def update_text_widget():
    while not text_queue.empty():
        text = text_queue.get()
        text_area.insert(tk.END, text)
        text_area.see(tk.END)
    
    root.after(200, update_text_widget)


# =========================
# START TRANSCRIPTION
# =========================

def start_transcription():
    set_wired_mic()
    
    worker = threading.Thread(target=process_audio)
    worker.daemon = True
    worker.start()
    
    print(f"Recording at {SAMPLE_RATE}Hz, {CHUNK_DURATION}s chunks")
    
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=audio_callback):
        
        while running:
            time.sleep(0.1)


# =========================
# TKINTER UI
# =========================

root = tk.Tk()
root.title("Live Malayalam Transcription")
root.geometry("900x600")
root.configure(bg="#1e1e1e")

text_area = ScrolledText(
    root,
    font=("Noto Sans Malayalam", 16),
    bg="#111111",
    fg="#00ff88",
    insertbackground="white",
    wrap=tk.WORD
)
text_area.pack(expand=True, fill="both")

# Add initial message
text_area.insert(tk.END, "🎤 Ready to transcribe Malayalam...\n\n")

# Start UI updater
root.after(200, update_text_widget)

# Start audio thread
threading.Thread(target=start_transcription, daemon=True).start()

root.mainloop()