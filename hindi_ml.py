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
import sys

# Safely import sounddevice
try:
    import sounddevice as sd
    SD_AVAILABLE = True
except Exception as e:
    print(f"⚠️ sounddevice import failed: {e}")
    SD_AVAILABLE = False

# Try importing scipy
try:
    from scipy import signal
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# =========================
# CONFIG
# =========================

SERVER_URL = "http://192.168.200.75:8000/transcribe"
SAMPLE_RATE = 16000
CHUNK_DURATION = 4
CHANNELS = 1

audio_queue = queue.Queue()
text_queue = queue.Queue()
running = True
is_recording = False
selected_language = "ml-en"

LANGUAGE_MODES = {
    "ml-en": "Malayalam + English",
    "hi-en": "Hindi + English", 
    "ml": "Malayalam Only",
    "hi": "Hindi Only"
}

# =========================
# AUDIO PREPROCESSING
# =========================

def preprocess_audio(audio_data):
    """Apply noise reduction and normalization"""
    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        audio_data = audio_data / max_val
    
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
    try:
        if status:
            print(f"⚠️ {status}")
        if is_recording:
            audio_queue.put(indata.copy())
    except Exception as e:
        print(f"Callback error: {e}")

# =========================
# SAVE WAV
# =========================

def save_wav(data):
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

def send_audio(audio_data, lang_mode):
    try:
        audio_data = preprocess_audio(audio_data)
        path = save_wav(audio_data)
        
        if not path:
            return
        
        start_time = time.time()
        
        with open(path, "rb") as f:
            files = {"file": ("audio.wav", f, "audio/wav")}
            data = {"language_mode": lang_mode}
            response = requests.post(SERVER_URL, files=files, data=data, timeout=30)
        
        latency = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            
            if result.get("success"):
                text = result.get("text", "").strip()
                
                if text:
                    text_queue.put({
                        "text": text,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "mode": lang_mode,
                        "detected": result.get("detected_language", ""),
                        "latency": latency
                    })
        
        os.remove(path)
        
    except Exception as e:
        print(f"Send error: {e}")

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
                
                rms = np.sqrt(np.mean(chunk**2))
                if rms > 0.01:
                    send_audio(chunk, selected_language)
                
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Process error: {e}")

# =========================
# GUI CLASS
# =========================

class TranscriptionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Multi-Language Live Transcription")
        self.root.geometry("1000x700")
        self.root.configure(bg="#1a1a1a")
        
        self.audio_stream = None
        self.chunks_count = 0
        
        self.setup_ui()
        self.update_display()
        
    def setup_ui(self):
        # ==================== HEADER ====================
        header_frame = tk.Frame(self.root, bg="#1a1a1a")
        header_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(
            header_frame,
            text="🎤 Live Transcription",
            font=("Arial", 20, "bold"),
            bg="#1a1a1a",
            fg="#00ff88"
        ).pack(side=tk.LEFT)
        
        self.status_label = tk.Label(
            header_frame,
            text="● Ready",
            font=("Arial", 12, "bold"),
            bg="#1a1a1a",
            fg="#ffaa00"
        )
        self.status_label.pack(side=tk.RIGHT, padx=20)
        
        # ==================== LANGUAGE SELECTION ====================
        lang_frame = tk.Frame(self.root, bg="#2a2a2a", relief=tk.RAISED, borderwidth=2)
        lang_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(
            lang_frame,
            text="Select Language Mode:",
            font=("Arial", 12, "bold"),
            bg="#2a2a2a",
            fg="#ffffff"
        ).pack(side=tk.LEFT, padx=15, pady=10)
        
        self.lang_buttons = {}
        for mode, label in LANGUAGE_MODES.items():
            btn = tk.Button(
                lang_frame,
                text=label,
                font=("Arial", 10, "bold"),
                bg="#444444",
                fg="white",
                activebackground="#555555",
                command=lambda m=mode: self.select_language(m),
                padx=15,
                pady=8,
                relief=tk.RAISED,
                borderwidth=2
            )
            btn.pack(side=tk.LEFT, padx=5)
            self.lang_buttons[mode] = btn
        
        self.select_language("ml-en")
        
        # ==================== CONTROLS ====================
        control_frame = tk.Frame(self.root, bg="#2a2a2a")
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.record_btn = tk.Button(
            control_frame,
            text="▶ Start Recording",
            font=("Arial", 12, "bold"),
            bg="#00aa44",
            fg="white",
            activebackground="#00cc55",
            command=self.toggle_recording,
            padx=25,
            pady=10
        )
        self.record_btn.pack(side=tk.LEFT, padx=10, pady=10)
        
        tk.Button(
            control_frame,
            text="🗑️ Clear",
            font=("Arial", 11),
            bg="#aa4400",
            fg="white",
            activebackground="#cc5500",
            command=self.clear_text,
            padx=20,
            pady=10
        ).pack(side=tk.LEFT, padx=5)
        
        self.mode_display = tk.Label(
            control_frame,
            text="Mode: Malayalam + English",
            font=("Arial", 11, "bold"),
            bg="#2a2a2a",
            fg="#00ff88"
        )
        self.mode_display.pack(side=tk.RIGHT, padx=20)
        
        # ==================== STATS ====================
        stats_frame = tk.Frame(self.root, bg="#2a2a2a")
        stats_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.stats_label = tk.Label(
            stats_frame,
            text="Chunks: 0 | Last: -- | Latency: --",
            font=("Arial", 9),
            bg="#2a2a2a",
            fg="#aaaaaa"
        )
        self.stats_label.pack(padx=10, pady=5)
        
        # ==================== TEXT DISPLAY ====================
        text_frame = tk.Frame(self.root, bg="#1a1a1a")
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.text_area = scrolledtext.ScrolledText(
            text_frame,
            font=("Noto Sans", 14),
            bg="#0d0d0d",
            fg="#00ff88",
            insertbackground="#00ff88",
            wrap=tk.WORD,
            relief=tk.FLAT,
            padx=15,
            pady=15
        )
        self.text_area.pack(fill=tk.BOTH, expand=True)
        
        self.text_area.insert(
            tk.END,
            "═══════════════════════════════════════\n"
            "   Multi-Language Live Transcription\n"
            "═══════════════════════════════════════\n\n"
            "🎤 Select language mode and click 'Start Recording'\n\n"
            "📌 Supported modes:\n"
            "   • Malayalam + English (mixed)\n"
            "   • Hindi + English (mixed)\n"
            "   • Malayalam only\n"
            "   • Hindi only\n\n"
        )
        
        self.text_area.tag_config("timestamp", foreground="#888888")
        self.text_area.tag_config("ml-mode", foreground="#00ff88")
        self.text_area.tag_config("hi-mode", foreground="#ff8844")
    
    def select_language(self, mode):
        global selected_language
        selected_language = mode
        
        for m, btn in self.lang_buttons.items():
            if m == mode:
                btn.config(bg="#00aa44", relief=tk.SUNKEN)
            else:
                btn.config(bg="#444444", relief=tk.RAISED)
        
        self.mode_display.config(text=f"Mode: {LANGUAGE_MODES[mode]}")
        print(f"✓ Language mode: {LANGUAGE_MODES[mode]}")
    
    def toggle_recording(self):
        global is_recording
        
        if not SD_AVAILABLE:
            self.text_area.insert(tk.END, "\n❌ ERROR: sounddevice not available!\n", "error")
            return
        
        is_recording = not is_recording
        
        if is_recording:
            # Start audio stream
            if not self.start_audio_stream():
                is_recording = False
                return
            
            self.record_btn.config(
                text="⏸ Stop Recording",
                bg="#aa0000",
                activebackground="#cc0000"
            )
            self.status_label.config(text="● Recording", fg="#00ff00")
            
            for btn in self.lang_buttons.values():
                btn.config(state=tk.DISABLED)
        else:
            # Stop audio stream
            self.stop_audio_stream()
            
            self.record_btn.config(
                text="▶ Start Recording",
                bg="#00aa44",
                activebackground="#00cc55"
            )
            self.status_label.config(text="● Paused", fg="#ffaa00")
            
            for btn in self.lang_buttons.values():
                btn.config(state=tk.NORMAL)
    
    def start_audio_stream(self):
        """Safely start audio stream"""
        try:
            print("🎤 Starting audio stream...")
            
            self.audio_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                callback=audio_callback,
                blocksize=int(SAMPLE_RATE * 0.1)
            )
            self.audio_stream.start()
            
            print("✓ Audio stream started")
            return True
            
        except Exception as e:
            print(f"❌ Audio stream error: {e}")
            self.text_area.insert(tk.END, f"\n❌ Audio Error: {e}\n\n", "error")
            self.text_area.insert(tk.END, "Try:\n1. Check microphone connection\n2. Restart application\n3. Run: sudo apt-get install portaudio19-dev\n", "error")
            return False
    
    def stop_audio_stream(self):
        """Safely stop audio stream"""
        if self.audio_stream:
            try:
                self.audio_stream.stop()
                self.audio_stream.close()
                self.audio_stream = None
                print("✓ Audio stream stopped")
            except Exception as e:
                print(f"⚠️ Error stopping stream: {e}")
    
    def clear_text(self):
        self.text_area.delete(1.0, tk.END)
        self.chunks_count = 0
    
    def update_display(self):
        while not text_queue.empty():
            data = text_queue.get()
            
            self.chunks_count += 1
            
            ts = data["timestamp"]
            text = data["text"]
            mode = data["mode"]
            detected = data["detected"]
            latency = data["latency"]
            
            tag = "ml-mode" if mode.startswith("ml") else "hi-mode"
            
            self.text_area.insert(tk.END, f"[{ts}] ", "timestamp")
            self.text_area.insert(tk.END, f"{text}\n\n", tag)
            self.text_area.see(tk.END)
            
            self.stats_label.config(
                text=f"Chunks: {self.chunks_count} | Last: {detected.upper()} | Latency: {latency:.2f}s"
            )
        
        self.root.after(100, self.update_display)
    
    def on_close(self):
        """Clean shutdown"""
        global running
        running = False
        self.stop_audio_stream()
        self.root.destroy()

# =========================
# MAIN
# =========================

if __name__ == "__main__":
    print("Multi-Language Live Transcription")
    print("=" * 50)
    
    # Check sounddevice
    if not SD_AVAILABLE:
        print("❌ sounddevice not available!")
        print("Install: pip install sounddevice")
        print("System: sudo apt-get install portaudio19-dev")
        sys.exit(1)
    
    # Test sounddevice
    try:
        print("\nTesting sounddevice...")
        devices = sd.query_devices()
        print(f"✓ Found {len(devices)} audio devices")
        print(f"  Default input: {sd.query_devices(kind='input')['name']}")
    except Exception as e:
        print(f"❌ sounddevice test failed: {e}")
        print("\nFix:")
        print("  sudo apt-get install --reinstall portaudio19-dev")
        print("  pip uninstall sounddevice -y")
        print("  pip install sounddevice")
        sys.exit(1)
    
    # Test server
    try:
        response = requests.get(SERVER_URL.replace("/transcribe", "/"), timeout=5)
        if response.status_code == 200:
            info = response.json()
            print(f"✓ Server connected")
            print(f"  Modes: {info.get('supported_modes')}")
            print(f"  Device: {info.get('device')}")
        else:
            print("⚠️ Server responded but may have issues")
    except Exception as e:
        print(f"❌ Cannot connect to server: {e}")
        print(f"   Check: {SERVER_URL}")
    
    print("\nStarting GUI...")
    
    # Start processing thread
    threading.Thread(target=process_audio, daemon=True).start()
    
    # Start GUI
    root = tk.Tk()
    app = TranscriptionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        running = False