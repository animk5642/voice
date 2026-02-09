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
from tkinter import ttk, scrolledtext
from datetime import datetime

# Try importing scipy, if fails use basic processing
try:
    from scipy import signal
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("⚠️ scipy not available, using basic processing")

# =========================
# CONFIG
# =========================

SERVER_URL = "http://192.168.200.75:8000/transcribe"
SAMPLE_RATE = 16000
CHUNK_DURATION = 4
CHANNELS = 1

audio_queue = queue.Queue()
text_queue = queue.Queue()
stats_queue = queue.Queue()
running = True
is_recording = False

# =========================
# AUDIO PREPROCESSING
# =========================

def preprocess_audio(audio_data):
    """Apply noise reduction and normalization"""
    # Normalize
    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        audio_data = audio_data / max_val
    
    # High-pass filter only if scipy available
    if SCIPY_AVAILABLE:
        try:
            sos = signal.butter(10, 100, 'hp', fs=SAMPLE_RATE, output='sos')
            audio_data = signal.sosfilt(sos, audio_data.flatten())
            return audio_data.reshape(-1, 1)
        except:
            pass
    
    return audio_data

# =========================
# AUDIO CALLBACK
# =========================

def audio_callback(indata, frames, time_info, status):
    """Called for each audio block"""
    if status:
        print(f"⚠️ Audio status: {status}")
    if is_recording:
        try:
            audio_queue.put(indata.copy())
        except Exception as e:
            print(f"Queue error: {e}")

# =========================
# SAVE WAV
# =========================

def save_wav(data):
    """Save audio data as WAV file"""
    try:
        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        
        with wave.open(temp.name, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((data * 32767).astype(np.int16))
        
        return temp.name
    except Exception as e:
        print(f"WAV save error: {e}")
        return None

# =========================
# SEND TO SERVER
# =========================

def send_audio(audio_data):
    """Send audio to server and get transcription"""
    try:
        # Preprocess
        audio_data = preprocess_audio(audio_data)
        
        path = save_wav(audio_data)
        if not path:
            return
        
        start_time = time.time()
        
        with open(path, "rb") as f:
            files = {"file": ("audio.wav", f, "audio/wav")}
            response = requests.post(SERVER_URL, files=files, timeout=30)
        
        latency = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            text = result.get("text", "").strip()
            
            if text:
                text_queue.put({
                    "text": text,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "language": result.get("language", "unknown"),
                    "detected": result.get("detected_language", "unknown"),
                    "ml_conf": result.get("malayalam_confidence", 0.0),
                    "ta_conf": result.get("tamil_confidence", 0.0),
                    "forced": result.get("forced", False),
                    "latency": latency
                })
                
                stats_queue.put({
                    "ml_conf": result.get("malayalam_confidence", 0.0),
                    "ta_conf": result.get("tamil_confidence", 0.0),
                    "detected": result.get("detected_language", "unknown"),
                    "forced": result.get("forced", False),
                    "latency": latency
                })
        
        os.remove(path)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        stats_queue.put({"error": str(e)})

# =========================
# PROCESS AUDIO
# =========================

def process_audio():
    """Process audio chunks and send to server"""
    buffer = np.empty((0, 1), dtype=np.float32)
    
    while running:
        try:
            data = audio_queue.get(timeout=1)
            buffer = np.append(buffer, data, axis=0)
            
            if len(buffer) >= SAMPLE_RATE * CHUNK_DURATION:
                chunk = buffer[:SAMPLE_RATE * CHUNK_DURATION]
                buffer = buffer[SAMPLE_RATE * CHUNK_DURATION:]
                
                # Check volume
                rms = np.sqrt(np.mean(chunk**2))
                if rms > 0.01:
                    send_audio(chunk)
                
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Process error: {e}")

# =========================
# GUI
# =========================

class TranscriptionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Malayalam Live Transcription")
        self.root.geometry("900x600")
        self.root.configure(bg="#1a1a1a")
        
        self.setup_ui()
        self.update_displays()
        
    def setup_ui(self):
        # Title
        title_frame = tk.Frame(self.root, bg="#1a1a1a")
        title_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(
            title_frame,
            text="🎤 Malayalam Live Transcription",
            font=("Arial", 18, "bold"),
            bg="#1a1a1a",
            fg="#00ff88"
        ).pack(side=tk.LEFT)
        
        self.status_label = tk.Label(
            title_frame,
            text="● Ready",
            font=("Arial", 11, "bold"),
            bg="#1a1a1a",
            fg="#ffaa00"
        )
        self.status_label.pack(side=tk.RIGHT, padx=20)
        
        # Controls
        control_frame = tk.Frame(self.root, bg="#2a2a2a")
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.record_btn = tk.Button(
            control_frame,
            text="▶ Start Recording",
            font=("Arial", 11, "bold"),
            bg="#00aa44",
            fg="white",
            command=self.toggle_recording,
            padx=20,
            pady=8
        )
        self.record_btn.pack(side=tk.LEFT, padx=10, pady=10)
        
        tk.Button(
            control_frame,
            text="Clear",
            font=("Arial", 10),
            bg="#aa4400",
            fg="white",
            command=self.clear_text,
            padx=15,
            pady=8
        ).pack(side=tk.LEFT, padx=5)
        
        # Stats
        stats_frame = tk.Frame(self.root, bg="#2a2a2a")
        stats_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.stats_label = tk.Label(
            stats_frame,
            text="Waiting...",
            font=("Arial", 9),
            bg="#2a2a2a",
            fg="#aaaaaa"
        )
        self.stats_label.pack(padx=10, pady=5)
        
        # Text display
        self.text_area = scrolledtext.ScrolledText(
            self.root,
            font=("Noto Sans Malayalam", 14),
            bg="#0d0d0d",
            fg="#00ff88",
            wrap=tk.WORD,
            padx=15,
            pady=15
        )
        self.text_area.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.text_area.insert(tk.END, "Ready to transcribe Malayalam...\n\n")
    
    def toggle_recording(self):
        global is_recording
        is_recording = not is_recording
        
        if is_recording:
            self.record_btn.config(text="⏸ Stop", bg="#aa0000")
            self.status_label.config(text="● Recording", fg="#00ff00")
        else:
            self.record_btn.config(text="▶ Start Recording", bg="#00aa44")
            self.status_label.config(text="● Paused", fg="#ffaa00")
    
    def clear_text(self):
        self.text_area.delete(1.0, tk.END)
    
    def update_displays(self):
        # Update text
        while not text_queue.empty():
            data = text_queue.get()
            ts = data["timestamp"]
            text = data["text"]
            self.text_area.insert(tk.END, f"[{ts}] {text}\n\n")
            self.text_area.see(tk.END)
        
        # Update stats
        while not stats_queue.empty():
            data = stats_queue.get()
            if "error" in data:
                self.stats_label.config(text=f"Error: {data['error']}")
            else:
                ml = data.get("ml_conf", 0) * 100
                ta = data.get("ta_conf", 0) * 100
                det = data.get("detected", "?")
                forced = "Yes" if data.get("forced") else "No"
                lat = data.get("latency", 0)
                
                self.stats_label.config(
                    text=f"Detected: {det.upper()} | ML: {ml:.1f}% | TA: {ta:.1f}% | Forced: {forced} | Latency: {lat:.2f}s"
                )
        
        self.root.after(100, self.update_displays)

# =========================
# AUDIO STREAM
# =========================

def start_audio_stream():
    """Start audio capture"""
    print(f"🎤 Starting audio stream...")
    print(f"Sample rate: {SAMPLE_RATE}Hz")
    print(f"Chunk duration: {CHUNK_DURATION}s")
    
    # Start processing thread
    threading.Thread(target=process_audio, daemon=True).start()
    
    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            callback=audio_callback,
            blocksize=int(SAMPLE_RATE * 0.1)  # 100ms blocks
        ):
            print("✓ Audio stream started")
            while running:
                time.sleep(0.1)
    except Exception as e:
        print(f"❌ Audio stream error: {e}")
        print("\nTroubleshooting:")
        print("1. Check microphone connection")
        print("2. Run: python3 -c 'import sounddevice; print(sounddevice.query_devices())'")
        print("3. Install: sudo apt-get install portaudio19-dev")

# =========================
# MAIN
# =========================

if __name__ == "__main__":
    print("Malayalam Live Transcription Client")
    print("=" * 50)
    
    # Test imports
    print("Checking dependencies...")
    print(f"✓ sounddevice version: {sd.__version__}")
    print(f"✓ numpy version: {np.__version__}")
    if SCIPY_AVAILABLE:
        print(f"✓ scipy available")
    else:
        print(f"⚠️ scipy not available (optional)")
    
    # Test audio devices
    print("\nAvailable audio devices:")
    try:
        devices = sd.query_devices()
        print(devices)
    except Exception as e:
        print(f"❌ Cannot query devices: {e}")
        print("Fix: sudo apt-get install portaudio19-dev")
        exit(1)
    
    print("\nStarting GUI...")
    
    # Start GUI
    root = tk.Tk()
    app = TranscriptionApp(root)
    
    # Start audio thread
    threading.Thread(target=start_audio_stream, daemon=True).start()
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        running = False