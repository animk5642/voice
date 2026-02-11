#!/usr/bin/env python3
"""
test_gui.py

Multi-Language Live Transcription with GUI
Uses PyQt6 for stable GUI (avoids tkinter segfaults with audio)

Usage:
  python test_gui.py

Dependencies:
  pip install PyQt6 sounddevice numpy requests
"""

import sys
import numpy as np
import requests
import queue
import threading
import time
import tempfile
import wave
import os
from datetime import datetime

# Import PyQt6 BEFORE sounddevice to avoid segfaults
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTextEdit, QComboBox, QFrame, QGroupBox
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QFont, QColor, QPalette

# Import sounddevice AFTER Qt
import sounddevice as sd

# =========================
# CONFIG
# =========================

SERVER_URL = "http://192.168.200.75:8000/transcribe"
SAMPLE_RATE = 16000
CHUNK_DURATION = 5  # 5 seconds for better accuracy with Indian languages

# Audio threshold - higher = less noise, lower = more sensitive
AUDIO_THRESHOLD = 0.015  # Slightly lower to capture softer speech

# Global state
audio_queue = queue.Queue()
text_queue = queue.Queue()
running = True
is_recording = False
selected_language = "ml-en"
chunks_count = 0

# Updated language modes matching server (Speech-to-Text only, no translation)
LANGUAGE_MODES = {
    "ml-en": "Malayalam + English",
    "hi-en": "Hindi + English",
    "ml": "Malayalam Only",
    "hi": "Hindi Only",
    "en": "English Only",
    "auto": "Auto Detect"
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
            response = requests.post(SERVER_URL, files=files, data=data, timeout=60)  # Increased timeout
        
        latency = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            if result.get("success"):
                text = result.get("text", "").strip()
                
                # Filter out bad/hallucinated responses
                if text and is_valid_transcription(text):
                    chunks_count += 1
                    text_queue.put({
                        "text": text,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "mode": lang_mode,
                        "latency": latency,
                        "chunk": chunks_count
                    })
        
        os.remove(path)
    except Exception as e:
        text_queue.put({
            "text": f"[Error: {e}]",
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "mode": lang_mode,
            "latency": 0,
            "chunk": -1
        })


def is_valid_transcription(text):
    """Filter out common Whisper hallucinations and bad outputs"""
    if not text or len(text) < 2:
        return False
    
    # Skip if text is too short (likely noise)
    if len(text.strip()) < 3:
        return False
    
    # Skip common hallucinations
    hallucinations = [
        "thank you",
        "thanks for watching",
        "subscribe",
        "like and subscribe",
        "see you next time",
        "bye bye",
        "goodbye",
        "music",
        "[music]",
        "(music)",
        "...",
        "you",
        "the",
        "a",
        "i",
    ]
    
    text_lower = text.lower().strip()
    
    # Check for exact matches with common hallucinations
    if text_lower in hallucinations:
        return False
    
    # Check for repeated words/phrases (hallucination sign)
    words = text_lower.split()
    if len(words) >= 3:
        # If same word repeated more than 3 times, likely hallucination
        for word in set(words):
            if words.count(word) > 3 and len(word) > 2:
                return False
    
    return True


def process_audio():
    buffer = np.empty((0, 1), dtype=np.float32)
    while running:
        try:
            data = audio_queue.get(timeout=1)
            buffer = np.append(buffer, data, axis=0)
            
            if len(buffer) >= SAMPLE_RATE * CHUNK_DURATION:
                chunk = buffer[:SAMPLE_RATE * CHUNK_DURATION]
                buffer = buffer[SAMPLE_RATE * CHUNK_DURATION:]
                
                # Calculate RMS (audio energy level)
                rms = np.sqrt(np.mean(chunk**2))
                
                # Only send if audio is loud enough (filters silence/noise)
                if rms > AUDIO_THRESHOLD:
                    # Send in a separate thread to avoid blocking
                    threading.Thread(target=send_audio, args=(chunk, selected_language), daemon=True).start()
                else:
                    # Skip silent/quiet chunks
                    pass
        except queue.Empty:
            continue


# =========================
# GUI
# =========================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.stream = None
        self.init_ui()
        
        # Timer to update text from queue
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_text)
        self.update_timer.start(100)
        
        # Check server on startup
        QTimer.singleShot(500, self.check_server)
    
    def init_ui(self):
        self.setWindowTitle("🎤 Multi-Language Live Transcription")
        self.setMinimumSize(800, 600)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1a1a1a;
            }
            QLabel {
                color: #ffffff;
            }
            QPushButton {
                background-color: #333333;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #444444;
            }
            QPushButton:pressed {
                background-color: #222222;
            }
            QTextEdit {
                background-color: #0d0d0d;
                color: #00ff88;
                border: 1px solid #333;
                border-radius: 5px;
                padding: 10px;
            }
            QComboBox {
                background-color: #333333;
                color: white;
                border: none;
                padding: 8px 15px;
                border-radius: 5px;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox QAbstractItemView {
                background-color: #333333;
                color: white;
                selection-background-color: #00aa44;
            }
            QGroupBox {
                color: #888888;
                border: 1px solid #333;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        
        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # Header
        header = QHBoxLayout()
        
        title = QLabel("🎤 Live Transcription")
        title.setFont(QFont("Sans", 18, QFont.Weight.Bold))
        title.setStyleSheet("color: #00ff88;")
        header.addWidget(title)
        
        header.addStretch()
        
        self.status_label = QLabel("● Ready")
        self.status_label.setFont(QFont("Sans", 12, QFont.Weight.Bold))
        self.status_label.setStyleSheet("color: #ffaa00;")
        header.addWidget(self.status_label)
        
        layout.addLayout(header)
        
        # Controls row
        controls = QHBoxLayout()
        
        # Language selector
        lang_label = QLabel("Language:")
        lang_label.setFont(QFont("Sans", 11))
        controls.addWidget(lang_label)
        
        self.lang_combo = QComboBox()
        self.lang_combo.setFont(QFont("Sans", 10))
        for code, name in LANGUAGE_MODES.items():
            self.lang_combo.addItem(name, code)
        self.lang_combo.currentIndexChanged.connect(self.on_language_changed)
        self.lang_combo.setMinimumWidth(180)
        controls.addWidget(self.lang_combo)
        
        controls.addSpacing(20)
        
        # Record button
        self.record_btn = QPushButton("▶ Start Recording")
        self.record_btn.setFont(QFont("Sans", 11, QFont.Weight.Bold))
        self.record_btn.setStyleSheet("""
            QPushButton {
                background-color: #00aa44;
                padding: 12px 25px;
            }
            QPushButton:hover {
                background-color: #00cc55;
            }
        """)
        self.record_btn.clicked.connect(self.toggle_recording)
        controls.addWidget(self.record_btn)
        
        # Clear button
        clear_btn = QPushButton("🗑 Clear")
        clear_btn.setFont(QFont("Sans", 10))
        clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #aa4400;
                padding: 12px 20px;
            }
            QPushButton:hover {
                background-color: #cc5500;
            }
        """)
        clear_btn.clicked.connect(self.clear_text)
        controls.addWidget(clear_btn)
        
        controls.addStretch()
        
        # Stats label
        self.stats_label = QLabel("Chunks: 0 | Latency: --")
        self.stats_label.setFont(QFont("Sans", 10))
        self.stats_label.setStyleSheet("color: #888888;")
        controls.addWidget(self.stats_label)
        
        layout.addLayout(controls)
        
        # Text area
        self.text_area = QTextEdit()
        self.text_area.setFont(QFont("Monospace", 11))
        self.text_area.setReadOnly(True)
        self.text_area.setPlaceholderText("Transcription will appear here...")
        self.text_area.append("Multi-Language Live Transcription")
        self.text_area.append("=" * 50)
        self.text_area.append("")
        self.text_area.append("Select language mode and click 'Start Recording'")
        self.text_area.append("")
        layout.addWidget(self.text_area)
        
        # Footer
        footer = QLabel("Press Start to begin • Speak clearly into your microphone")
        footer.setFont(QFont("Sans", 9))
        footer.setStyleSheet("color: #666666;")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(footer)
    
    def check_server(self):
        """Check if the transcription server is available"""
        try:
            r = requests.get(SERVER_URL.replace("/transcribe", "/"), timeout=5)
            if r.status_code == 200:
                info = r.json()
                self.text_area.append(f"✓ Server connected")
                self.text_area.append(f"  Modes: {info.get('supported_modes')}")
                self.text_area.append(f"  Device: {info.get('device')}")
                self.text_area.append("")
                self.status_label.setText("● Server Ready")
                self.status_label.setStyleSheet("color: #00ff88;")
            else:
                self.text_area.append("⚠️ Server returned unexpected response")
        except Exception as e:
            self.text_area.append(f"⚠️ Cannot connect to server: {e}")
            self.text_area.append("   Make sure the server is running at:")
            self.text_area.append(f"   {SERVER_URL}")
            self.text_area.append("")
            self.status_label.setText("● Server Offline")
            self.status_label.setStyleSheet("color: #ff4444;")
    
    def on_language_changed(self, index):
        global selected_language
        selected_language = self.lang_combo.currentData()
        self.text_area.append(f"→ Language changed to: {LANGUAGE_MODES[selected_language]}")
    
    def toggle_recording(self):
        global is_recording
        
        if not is_recording:
            # Start recording
            try:
                self.stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    callback=audio_callback,
                    blocksize=int(SAMPLE_RATE * 0.1)
                )
                self.stream.start()
                is_recording = True
                
                self.record_btn.setText("⏹ Stop Recording")
                self.record_btn.setStyleSheet("""
                    QPushButton {
                        background-color: #aa0000;
                        padding: 12px 25px;
                    }
                    QPushButton:hover {
                        background-color: #cc0000;
                    }
                """)
                self.status_label.setText("● Recording")
                self.status_label.setStyleSheet("color: #ff4444;")
                self.lang_combo.setEnabled(False)
                
                self.text_area.append("")
                self.text_area.append(f"🔴 Recording started ({LANGUAGE_MODES[selected_language]})")
                self.text_area.append("-" * 50)
                
            except Exception as e:
                self.text_area.append(f"❌ Failed to start recording: {e}")
        else:
            # Stop recording
            is_recording = False
            
            if self.stream:
                try:
                    self.stream.stop()
                    self.stream.close()
                    self.stream = None
                except:
                    pass
            
            self.record_btn.setText("▶ Start Recording")
            self.record_btn.setStyleSheet("""
                QPushButton {
                    background-color: #00aa44;
                    padding: 12px 25px;
                }
                QPushButton:hover {
                    background-color: #00cc55;
                }
            """)
            self.status_label.setText("● Stopped")
            self.status_label.setStyleSheet("color: #ffaa00;")
            self.lang_combo.setEnabled(True)
            
            self.text_area.append("")
            self.text_area.append("⏸️ Recording stopped")
            self.text_area.append("")
    
    def clear_text(self):
        global chunks_count
        chunks_count = 0
        self.text_area.clear()
        self.text_area.append("Multi-Language Live Transcription")
        self.text_area.append("=" * 50)
        self.text_area.append("")
        self.stats_label.setText("Chunks: 0 | Latency: --")
    
    def update_text(self):
        """Called by timer to update text from queue"""
        while not text_queue.empty():
            try:
                data = text_queue.get_nowait()
                
                ts = data["timestamp"]
                text = data["text"]
                latency = data["latency"]
                chunk = data["chunk"]
                
                if chunk > 0:
                    self.text_area.append(f"[{ts}] {text}")
                    self.stats_label.setText(f"Chunks: {chunk} | Latency: {latency:.2f}s")
                else:
                    # Error message
                    self.text_area.append(f"[{ts}] {text}")
                
                # Auto-scroll to bottom
                scrollbar = self.text_area.verticalScrollBar()
                scrollbar.setValue(scrollbar.maximum())
                
            except queue.Empty:
                break
    
    def closeEvent(self, event):
        """Handle window close"""
        global running, is_recording
        
        running = False
        is_recording = False
        
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except:
                pass
        
        event.accept()


def main():
    global running
    
    print("Multi-Language Live Transcription GUI")
    print("=" * 50)
    
    # Start audio processor thread
    print("Starting audio processor...")
    threading.Thread(target=process_audio, daemon=True).start()
    
    # Create Qt application
    print("Starting GUI...")
    app = QApplication(sys.argv)
    
    # Set application-wide dark theme
    app.setStyle("Fusion")
    
    # Create and show main window
    window = MainWindow()
    window.show()
    
    # Run event loop
    try:
        exit_code = app.exec()
    finally:
        running = False
    
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
