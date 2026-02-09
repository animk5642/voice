#!/usr/bin/env python3
"""
live_transcribe.py

Continuously record audio from a selected input device (Bluetooth earbuds or other)
and transcribe English speech in real-time using OpenAI Whisper.

This script records in chunks (default 5 seconds), transcribes each chunk, and displays
the transcription immediately. Press Ctrl+C to stop.

Usage examples:
  # auto-detect Bluetooth device and start live transcription
  python live_transcribe.py

  # specify device and chunk duration
  python live_transcribe.py --device 2 --chunk 3

  # use a smaller/faster model for lower latency
  python live_transcribe.py --model tiny.en --chunk 3

Dependencies:
  pip install sounddevice soundfile numpy openai-whisper

Press Ctrl+C to stop the live transcription.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import os
import time
import warnings
import gc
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

    print("Available input devices (index : name)")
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


def record_chunk(device: int, duration: float, samplerate: int, channels: int = 1) -> str:
    """Record a single audio chunk and save to a temporary WAV file.

    Returns the path to the written file.
    """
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
    return tf.name


def transcribe_chunk(model, audio_path: str, use_fp16: bool = False) -> str:
    """Transcribe a single audio chunk using the pre-loaded model."""
    try:
        result = model.transcribe(audio_path, language="en", fp16=use_fp16)
        text = result.get("text", "").strip()
        return text
    except Exception as e:
        return f"[Transcription error: {e}]"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Live transcription: continuously record and transcribe English speech from Bluetooth earbuds or other device."
    )
    p.add_argument("--device", "-d", type=int, default=None, help="Device index to record from (optional)")
    p.add_argument("--chunk", "-c", type=float, default=3.0, help="Chunk duration in seconds (default 3)")
    p.add_argument("--samplerate", "-r", type=int, default=16000, help="Samplerate to record at (default 16000)")
    p.add_argument(
        "--model", "-m", type=str, default="small.en", help="Whisper model to use (default small.en; use medium.en for better accuracy if you have enough RAM)"
    )
    p.add_argument("--gpu", action="store_true", help="Try to use GPU (default is CPU due to memory constraints)")
    p.add_argument("--verbose", "-v", action="store_true", help="Show timing information for each chunk")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    
    # Suppress the CPU/CUDA warning from Whisper
    warnings.filterwarnings("ignore", message=".*Performing inference on CPU when CUDA is available.*")
    
    try:
        dev = choose_device(args.device)
    except Exception as e:
        print("Could not choose device:", e, file=sys.stderr)
        return 2

    # determine channels (use 1 unless the device only supports more)
    devinfo = sd.query_devices(dev)
    max_ch = int(devinfo.get("max_input_channels", 1))
    channels = 1 if max_ch >= 1 else max_ch

    # Default to CPU for medium.en (GPU needs 5GB+ VRAM), unless --gpu flag is set
    if args.gpu:
        device = "cuda"
        use_fp16 = True
        print(f"\nLoading Whisper model '{args.model}' on GPU (this may take a while)...")
    else:
        device = "cpu"
        use_fp16 = False
        print(f"\nLoading Whisper model '{args.model}' on CPU (this may take a while)...")
        print("(Clearing memory cache before loading...)")
        gc.collect()  # Force garbage collection to free memory
    
    try:
        # Load model with download_root to ensure it's cached
        model = whisper.load_model(args.model, device=device, download_root=os.path.expanduser("~/.cache/whisper"))
        print(f"✓ Model loaded on {device.upper()}")
        
        # Clear memory after loading
        if device == "cpu":
            gc.collect()
    except Exception as e:
        if device == "cuda":
            print(f"GPU loading failed ({e}), trying CPU...")
            device = "cpu"
            use_fp16 = False
            gc.collect()
            try:
                model = whisper.load_model(args.model, device=device, download_root=os.path.expanduser("~/.cache/whisper"))
                print("✓ Model loaded on CPU")
                gc.collect()
            except Exception as e:
                print(f"Failed to load model: {e}", file=sys.stderr)
                return 3
        else:
            print(f"Failed to load model: {e}", file=sys.stderr)
            print("\nTip: If out of memory, try a smaller model with --model base.en or --model small.en")
            return 3

    print(f"\n✓ Starting live transcription (chunk={args.chunk}s, device={dev}, compute={device})...")
    print("Press Ctrl+C to stop.\n")
    print("=" * 60)

    chunk_count = 0
    try:
        while True:
            chunk_count += 1
            start_time = time.time()

            # Record chunk
            if args.verbose:
                print(f"[Chunk {chunk_count}] Recording {args.chunk}s...", end=" ", flush=True)
            try:
                wav_path = record_chunk(dev, args.chunk, args.samplerate, channels=channels)
            except Exception as e:
                print(f"\n[Chunk {chunk_count}] Recording error: {e}", file=sys.stderr)
                continue

            # Transcribe chunk (with GPU OOM handling)
            if args.verbose:
                print("Transcribing...", end=" ", flush=True)
            
            try:
                text = transcribe_chunk(model, wav_path, use_fp16=use_fp16)
            except RuntimeError as e:
                # Handle GPU out of memory during transcription
                if "out of memory" in str(e).lower() or "oom" in str(e).lower():
                    print(f"\n[Chunk {chunk_count}] GPU out of memory, reloading model on CPU...")
                    device = "cpu"
                    use_fp16 = False
                    try:
                        model = whisper.load_model(args.model, device=device)
                        print("✓ Model reloaded on CPU, continuing...")
                        text = transcribe_chunk(model, wav_path, use_fp16=use_fp16)
                    except Exception as reload_err:
                        print(f"Failed to reload on CPU: {reload_err}", file=sys.stderr)
                        text = "[Failed to transcribe]"
                else:
                    raise

            # Clean up temp file
            try:
                os.unlink(wav_path)
            except Exception:
                pass

            elapsed = time.time() - start_time

            # Display result
            if text:
                if args.verbose:
                    print(f"[{elapsed:.1f}s]")
                print(f"[{chunk_count}] {text}")
            else:
                if args.verbose:
                    print(f"[{elapsed:.1f}s]")
                print(f"[{chunk_count}] (silence or no speech detected)")

            print("-" * 60)

    except KeyboardInterrupt:
        print("\n\n✓ Live transcription stopped by user.")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
