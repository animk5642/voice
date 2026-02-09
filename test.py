# #!/usr/bin/env python3
# import numpy as np
# import requests
# import queue
# import threading
# import time
# import tempfile
# import wave
# import os
# import tkinter as tk
# from tkinter import scrolledtext
# from datetime import datetime
# import sys

# # =========================
# # CONFIG
# # =========================

# SERVER_URL = "http://192.168.200.75:8000/transcribe"
# SAMPLE_RATE = 16000
# CHUNK_DURATION = 4

# audio_queue = queue.Queue()
# text_queue = queue.Queue()
# running = True
# is_recording = False
# selected_language = "ml-en"

# LANGUAGE_MODES = {
#     "ml-en": "Malayalam + English",
#     "hi-en": "Hindi + English", 
#     "ml": "Malayalam Only",
#     "hi": "Hindi Only"
# }

# # =========================
# # LATE IMPORT SOUNDDEVICE
# # =========================

# sd = None

# def init_sounddevice():
#     """Import sounddevice only when needed"""
#     global sd
#     try:
#         import sounddevice as _sd
#         sd = _sd
#         print("✓ sounddevice loaded")
#         return True
#     except Exception as e:
#         print(f"✗ sounddevice failed: {e}")
#         return False

# # =========================
# # AUDIO FUNCTIONS
# # =========================

# def preprocess_audio(audio_data):
#     max_val = np.max(np.abs(audio_data))
#     if max_val > 0:
#         audio_data = audio_data / max_val
#     return audio_data

# def audio_callback(indata, frames, time_info, status):
#     if is_recording:
#         audio_queue.put(indata.copy())

# def save_wav(data):
#     temp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
#     with wave.open(temp.name, 'wb') as wf:
#         wf.setnchannels(1)
#         wf.setsampwidth(2)
#         wf.setframerate(SAMPLE_RATE)
#         wf.writeframes((data * 32767).astype(np.int16))
#     return temp.name

# def send_audio(audio_data, lang_mode):
#     try:
#         audio_data = preprocess_audio(audio_data)
#         path = save_wav(audio_data)
        
#         start_time = time.time()
        
#         with open(path, "rb") as f:
#             files = {"file": ("audio.wav", f, "audio/wav")}
#             data = {"language_mode": lang_mode}
#             response = requests.post(SERVER_URL, files=files, data=data, timeout=30)
        
#         latency = time.time() - start_time
        
#         if response.status_code == 200:
#             result = response.json()
#             if result.get("success"):
#                 text = result.get("text", "").strip()
#                 if text:
#                     text_queue.put({
#                         "text": text,
#                         "timestamp": datetime.now().strftime("%H:%M:%S"),
#                         "mode": lang_mode,
#                         "latency": latency
#                     })
        
#         os.remove(path)
#     except Exception as e:
#         print(f"Error: {e}")

# def process_audio():
#     buffer = np.empty((0, 1), dtype=np.float32)
#     while running:
#         try:
#             data = audio_queue.get(timeout=1)
#             buffer = np.append(buffer, data, axis=0)
            
#             if len(buffer) >= SAMPLE_RATE * CHUNK_DURATION:
#                 chunk = buffer[:SAMPLE_RATE * CHUNK_DURATION]
#                 buffer = buffer[SAMPLE_RATE * CHUNK_DURATION:]
                
#                 rms = np.sqrt(np.mean(chunk**2))
#                 if rms > 0.01:
#                     send_audio(chunk, selected_language)
#         except queue.Empty:
#             continue

# # =========================
# # GUI
# # =========================

# class App:
#     def __init__(self, root):
#         self.root = root
#         self.root.title("Multi-Language Transcription")
#         self.root.geometry("900x650")
#         self.root.configure(bg="#1a1a1a")
        
#         self.stream = None
#         self.chunks = 0
        
#         # Header
#         hdr = tk.Frame(root, bg="#1a1a1a")
#         hdr.pack(fill=tk.X, padx=10, pady=10)
        
#         tk.Label(hdr, text="🎤 Live Transcription", font=("Sans", 18, "bold"),
#                  bg="#1a1a1a", fg="#00ff88").pack(side=tk.LEFT)
        
#         self.status = tk.Label(hdr, text="● Ready", font=("Sans", 11, "bold"),
#                                bg="#1a1a1a", fg="#ffaa00")
#         self.status.pack(side=tk.RIGHT, padx=20)
        
#         # Language buttons
#         lang_f = tk.Frame(root, bg="#2a2a2a")
#         lang_f.pack(fill=tk.X, padx=10, pady=5)
        
#         tk.Label(lang_f, text="Language:", font=("Sans", 11, "bold"),
#                  bg="#2a2a2a", fg="white").pack(side=tk.LEFT, padx=10)
        
#         self.lang_btns = {}
#         for mode, label in LANGUAGE_MODES.items():
#             btn = tk.Button(lang_f, text=label, font=("Sans", 9),
#                            bg="#444", fg="white",
#                            command=lambda m=mode: self.select_lang(m),
#                            padx=12, pady=6)
#             btn.pack(side=tk.LEFT, padx=3)
#             self.lang_btns[mode] = btn
        
#         # Controls
#         ctrl_f = tk.Frame(root, bg="#2a2a2a")
#         ctrl_f.pack(fill=tk.X, padx=10, pady=5)
        
#         self.rec_btn = tk.Button(ctrl_f, text="▶ Start", font=("Sans", 11, "bold"),
#                                  bg="#00aa44", fg="white",
#                                  command=self.toggle, padx=20, pady=8)
#         self.rec_btn.pack(side=tk.LEFT, padx=10, pady=8)
        
#         tk.Button(ctrl_f, text="Clear", font=("Sans", 10),
#                  bg="#aa4400", fg="white",
#                  command=self.clear, padx=15, pady=8).pack(side=tk.LEFT)
        
#         # CREATE mode_lbl BEFORE calling select_lang()
#         self.mode_lbl = tk.Label(ctrl_f, text="Mode: Malayalam+English",
#                                  font=("Sans", 10), bg="#2a2a2a", fg="#00ff88")
#         self.mode_lbl.pack(side=tk.RIGHT, padx=15)
        
#         # NOW call select_lang
#         self.select_lang("ml-en")
        
#         # Stats
#         stats_f = tk.Frame(root, bg="#2a2a2a")
#         stats_f.pack(fill=tk.X, padx=10, pady=5)
        
#         self.stats_lbl = tk.Label(stats_f, text="Chunks: 0", font=("Sans", 9),
#                                   bg="#2a2a2a", fg="#aaa")
#         self.stats_lbl.pack(pady=5)
        
#         # Text area
#         self.text = scrolledtext.ScrolledText(root, font=("Monospace", 11),
#                                               bg="#0d0d0d", fg="#00ff88",
#                                               wrap=tk.WORD, padx=10, pady=10)
#         self.text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
#         self.text.insert(tk.END, "Multi-Language Live Transcription\n")
#         self.text.insert(tk.END, "=" * 40 + "\n\n")
#         self.text.insert(tk.END, "Select mode and click Start.\n\n")
        
#         self.update_ui()
    
#     def select_lang(self, mode):
#         global selected_language
#         selected_language = mode
        
#         for m, btn in self.lang_btns.items():
#             btn.config(bg="#00aa44" if m == mode else "#444")
        
#         self.mode_lbl.config(text=f"Mode: {LANGUAGE_MODES[mode]}")
    
#     def toggle(self):
#         global is_recording
        
#         if not sd:
#             if not init_sounddevice():
#                 self.text.insert(tk.END, "\n❌ sounddevice failed to load!\n")
#                 return
        
#         is_recording = not is_recording
        
#         if is_recording:
#             if not self.start_stream():
#                 is_recording = False
#                 return
            
#             self.rec_btn.config(text="⏸ Stop", bg="#aa0000")
#             self.status.config(text="● Recording", fg="#00ff00")
            
#             for btn in self.lang_btns.values():
#                 btn.config(state=tk.DISABLED)
#         else:
#             self.stop_stream()
#             self.rec_btn.config(text="▶ Start", bg="#00aa44")
#             self.status.config(text="● Paused", fg="#ffaa00")
            
#             for btn in self.lang_btns.values():
#                 btn.config(state=tk.NORMAL)
    
#     def start_stream(self):
#         try:
#             self.stream = sd.InputStream(
#                 samplerate=SAMPLE_RATE,
#                 channels=1,
#                 dtype="float32",
#                 callback=audio_callback,
#                 blocksize=int(SAMPLE_RATE * 0.1)
#             )
#             self.stream.start()
#             print("✓ Stream started")
#             return True
#         except Exception as e:
#             self.text.insert(tk.END, f"\n❌ Stream error: {e}\n")
#             return False
    
#     def stop_stream(self):
#         if self.stream:
#             try:
#                 self.stream.stop()
#                 self.stream.close()
#                 self.stream = None
#             except:
#                 pass
    
#     def clear(self):
#         self.text.delete(1.0, tk.END)
#         self.chunks = 0
    
#     def update_ui(self):
#         while not text_queue.empty():
#             data = text_queue.get()
#             self.chunks += 1
            
#             ts = data["timestamp"]
#             text = data["text"]
#             lat = data["latency"]
            
#             self.text.insert(tk.END, f"[{ts}] {text}\n\n")
#             self.text.see(tk.END)
            
#             self.stats_lbl.config(text=f"Chunks: {self.chunks} | Latency: {lat:.2f}s")
        
#         self.root.after(100, self.update_ui)
    
#     def on_close(self):
#         global running
#         running = False
#         self.stop_stream()
#         self.root.destroy()

# # =========================
# # MAIN
# # =========================

# if __name__ == "__main__":
#     print("Multi-Language Transcription")
#     print("=" * 50)
    
#     # Test server
#     try:
#         r = requests.get(SERVER_URL.replace("/transcribe", "/"), timeout=5)
#         if r.status_code == 200:
#             print("✓ Server OK:", r.json())
#     except Exception as e:
#         print(f"✗ Server error: {e}")
    
#     # Start processor
#     threading.Thread(target=process_audio, daemon=True).start()
    
#     # Start GUI
#     print("Starting GUI...")
#     root = tk.Tk()
#     app = App(root)
#     root.protocol("WM_DELETE_WINDOW", app.on_close)
    
#     try:
#         root.mainloop()
#     finally:
#         running = False




#!/usr/bin/env python3
import numpy as np
import requests
import queue
import threading
import time
import tempfile
import wave
import os
from datetime import datetime
import sounddevice as sd

# =========================
# CONFIG
# =========================

SERVER_URL = "http://192.168.200.75:8000/transcribe"
SAMPLE_RATE = 16000
CHUNK_DURATION = 4

audio_queue = queue.Queue()
running = True
is_recording = False
selected_language = "ml-en"
chunks_count = 0

LANGUAGE_MODES = {
    "1": ("ml-en", "Malayalam + English"),
    "2": ("hi-en", "Hindi + English"), 
    "3": ("ml", "Malayalam Only"),
    "4": ("hi", "Hindi Only")
}

# =========================
# AUDIO FUNCTIONS
# =========================

def preprocess_audio(audio_data):
    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        audio_data = audio_data / max_val
    return audio_data

def audio_callback(indata, frames, time_info, status):
    if is_recording:
        audio_queue.put(indata.copy())

def save_wav(data):
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with wave.open(temp.name, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes((data * 32767).astype(np.int16))
    return temp.name

def send_audio(audio_data, lang_mode):
    global chunks_count
    try:
        audio_data = preprocess_audio(audio_data)
        path = save_wav(audio_data)
        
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
                    chunks_count += 1
                    ts = datetime.now().strftime("%H:%M:%S")
                    print(f"\n[{ts}] {text}")
                    print(f"    └─ Chunk #{chunks_count} | Latency: {latency:.2f}s")
        
        os.remove(path)
    except Exception as e:
        print(f"❌ Error: {e}")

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

def print_menu():
    print("\n" + "="*60)
    print("MULTI-LANGUAGE LIVE TRANSCRIPTION")
    print("="*60)
    print("\nSelect Language Mode:")
    for key, (code, name) in LANGUAGE_MODES.items():
        marker = "→" if code == selected_language else " "
        print(f"  {marker} [{key}] {name}")
    print("\nControls:")
    print("  [s] Start/Stop Recording")
    print("  [1-4] Change Language")
    print("  [q] Quit")
    print("="*60)

def main():
    global running, is_recording, selected_language
    
    print("\n🎤 Multi-Language Live Transcription")
    print("="*60)
    
    # Test server
    try:
        r = requests.get(SERVER_URL.replace("/transcribe", "/"), timeout=5)
        if r.status_code == 200:
            info = r.json()
            print(f"✓ Server connected")
            print(f"  Modes: {info.get('supported_modes')}")
            print(f"  Device: {info.get('device')}")
        else:
            print("⚠️ Server issue")
    except Exception as e:
        print(f"❌ Cannot connect to server: {e}")
        return
    
    # Test audio
    print("\n✓ Testing audio devices...")
    devices = sd.query_devices()
    default_input = sd.query_devices(kind='input')
    print(f"  Using: {default_input['name']}")
    
    # Start audio processor
    print("\n✓ Starting audio processor...")
    threading.Thread(target=process_audio, daemon=True).start()
    
    # Start audio stream
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=audio_callback,
        blocksize=int(SAMPLE_RATE * 0.1)
    )
    
    print_menu()
    
    try:
        while running:
            cmd = input("\nCommand: ").strip().lower()
            
            if cmd == 'q':
                print("\n👋 Shutting down...")
                running = False
                break
            
            elif cmd == 's':
                is_recording = not is_recording
                if is_recording:
                    stream.start()
                    print(f"\n🔴 RECORDING ({LANGUAGE_MODES[next(k for k,v in LANGUAGE_MODES.items() if v[0]==selected_language)][1]})")
                else:
                    stream.stop()
                    print("\n⏸️  PAUSED")
            
            elif cmd in LANGUAGE_MODES:
                old_lang = selected_language
                selected_language = LANGUAGE_MODES[cmd][0]
                print(f"\n✓ Changed: {LANGUAGE_MODES[cmd][1]}")
                
                if is_recording:
                    print("  ⚠️  Stop and restart recording to apply changes")
            
            else:
                print_menu()
    
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted")
    
    finally:
        running = False
        stream.stop()
        stream.close()

if __name__ == "__main__":
    main()