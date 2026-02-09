#!/usr/bin/env python3
"""
bluetooth_transcribe.py

Record audio from a selected input device (auto-detects Bluetooth earbud when possible)
and transcribe English speech using OpenAI Whisper.

Usage examples:
  # list devices and auto-select Bluetooth if available
  python bluetooth_transcribe.py --duration 10

  # force a device index and record for 5 seconds
  python bluetooth_transcribe.py --device 2 --duration 5

Dependencies:
  pip install sounddevice soundfile numpy --upgrade
  pip install openai-whisper  # or the whisper package available in your environment

Note: You may already have these packages inside your project's virtualenv. If you get
ImportError, install the packages into the virtualenv you use to run this script.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import os
from typing import Optional

try:
    import sounddevice as sd
    import soundfile as sf
    import numpy as np
except Exception as e:
    print(
        "Missing audio dependencies. Please install: sounddevice soundfile numpy\n"
        "In your project's virtualenv run: pip install sounddevice soundfile numpy",
        file=sys.stderr,
    )
    raise

try:
    import whisper
except Exception:
    print(
        "Missing Whisper. Install it with: pip install openai-whisper\n"
        "Or ensure your environment has a compatible 'whisper' package.",
        file=sys.stderr,
    )
    raise


def list_input_devices() -> list:
    devices = sd.query_devices()
    input_devices = []
    for i, d in enumerate(devices):
        if d.get("max_input_channels", 0) > 0:
            input_devices.append((i, d))
    return input_devices


def find_bluetooth_device() -> Optional[int]:
    """Try to find a Bluetooth earbud/microphone by common name hints.

    Returns device index if found, otherwise None.
    """
    hints = ["bluetooth", "bt", "earbud", "airpod", "headset", "headphones"]
    for i, d in enumerate(sd.query_devices()):
        name = str(d.get("name", "")).lower()
        if d.get("max_input_channels", 0) <= 0:
            continue
        for hint in hints:
            if hint in name:
                return i
    return None


def choose_device(device_arg: Optional[int]) -> int:
    if device_arg is not None:
        # verify it's valid
        try:
            dev = sd.query_devices(device_arg)
        except Exception:
            raise ValueError(f"Device index {device_arg} is not valid")
        if dev.get("max_input_channels", 0) <= 0:
            raise ValueError(f"Device {device_arg} has no input channels")
        return device_arg

    # try automatic bluetooth detection
    bt = find_bluetooth_device()
    if bt is not None:
        print(f"Auto-detected Bluetooth device index: {bt}")
        return bt

    # fallback: list input devices and ask user to choose
    inputs = list_input_devices()
    if not inputs:
        raise RuntimeError("No input devices found on the system")

    print("Available input devices (index : name)" )
    for idx, d in inputs:
        print(f"{idx}: {d.get('name')} (max_in={d.get('max_input_channels')})")

    while True:
        choice = input("Enter device index to use: ").strip()
        if not choice:
            continue
        try:
            ci = int(choice)
            dev = sd.query_devices(ci)
            if dev.get("max_input_channels", 0) <= 0:
                print("That device has no input channels. Pick another.")
                continue
            return ci
        except Exception as e:
            print("Invalid selection, try again:", e)


def record_to_file(device: int, duration: float, samplerate: int, channels: int = 1) -> str:
    """Record audio from device for duration seconds and save to a temporary WAV file.

    Returns the path to the written file.
    """
    print(f"Recording from device {device} for {duration} seconds (sr={samplerate})...")
    sd.default.device = device
    sd.default.samplerate = samplerate

    frames = int(duration * samplerate)
    try:
        recording = sd.rec(frames, samplerate=samplerate, channels=channels, dtype="float32")
        sd.wait()
    except Exception as e:
        raise RuntimeError(f"Recording failed: {e}")

    # write to temp WAV file
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tf.close()
    sf.write(tf.name, recording, samplerate)
    print(f"Saved recording to {tf.name}")
    return tf.name


def transcribe_file(model_name: str, audio_path: str) -> str:
    print(f"Loading Whisper model '{model_name}' (this may take a while)...")
    # Force CPU to avoid GPU memory issues
    model = whisper.load_model(model_name, device="cpu")
    print("Transcribing (language='en') on CPU...")
    # Force English to avoid language detection mistakes
    result = model.transcribe(audio_path, language="en", fp16=False)
    text = result.get("text", "").strip()
    return text


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record from Bluetooth earbuds (or chosen device) and transcribe English speech with Whisper.")
    p.add_argument("--device", "-d", type=int, default=None, help="Device index to record from (optional)")
    p.add_argument("--duration", "-t", type=float, default=8.0, help="Recording duration in seconds")
    p.add_argument("--samplerate", "-r", type=int, default=16000, help="Samplerate to record at (default 16000)")
    p.add_argument("--model", "-m", type=str, default="small.en", help="Whisper model to use (default medium.en)")
    p.add_argument("--keep", action="store_true", help="Keep the recorded WAV file instead of deleting it")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        dev = choose_device(args.device)
    except Exception as e:
        print("Could not choose device:", e, file=sys.stderr)
        return 2

    # determine channels (use 1 unless the device only supports more)
    devinfo = sd.query_devices(dev)
    max_ch = int(devinfo.get("max_input_channels", 1))
    channels = 1 if max_ch >= 1 else max_ch

    try:
        wav_path = record_to_file(dev, args.duration, args.samplerate, channels=channels)
    except Exception as e:
        print("Recording error:", e, file=sys.stderr)
        return 3

    try:
        text = transcribe_file(args.model, wav_path)
    except Exception as e:
        print("Transcription failed:", e, file=sys.stderr)
        if not args.keep:
            try:
                os.unlink(wav_path)
            except Exception:
                pass
        return 4

    print("\n--- Transcription (English) ---\n")
    print(text)
    print("\n--- end ---\n")

    if not args.keep:
        try:
            os.unlink(wav_path)
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
