#!/usr/bin/env python3
"""
server.py - Faster Whisper Speech-to-Text Server

Features:
- Real-time speech recognition (4-8x faster than OpenAI Whisper)
- Output in SAME language as input (Malayalam, Hindi, English)
- GPU acceleration with large-v3 model
- Optimized for accuracy and speed

Run with:
  uvicorn server:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
import torch
import tempfile
import shutil
import os
import time
import re

app = FastAPI(title="Faster Whisper Speech-to-Text Server", version="3.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# CONFIGURATION
# =========================

device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"

print(f"{'='*60}")
print(f"Faster Whisper Speech-to-Text Server")
print(f"{'='*60}")
print(f"Device: {device}")
print(f"Compute Type: {compute_type}")

if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Load large-v2 for best accuracy with Indian languages (v2 is more stable than v3)
MODEL_NAME = "large-v2"
print(f"\nLoading model: {MODEL_NAME}...")

model = WhisperModel(
    MODEL_NAME,
    device=device,
    compute_type=compute_type,
    download_root=None,
    local_files_only=False
)

print(f"✓ Model loaded!")
print(f"{'='*60}")

# =========================
# LANGUAGE CONFIGURATION
# =========================

# Prompts help Whisper recognize the language better
LANGUAGE_CONFIG = {
    # Malayalam - Output in Malayalam script
    "ml": {
        "whisper_lang": "ml",
        "prompt": "ഇത് മലയാളം ഭാഷയിലാണ്.",
        "description": "Malayalam → Malayalam"
    },
    # Malayalam + English code-switching
    "ml-en": {
        "whisper_lang": "ml",
        "prompt": "This is a mix of Malayalam and English. ഇത് മലയാളവും ഇംഗ്ലീഷും ആണ്.",
        "description": "Malayalam + English mixed"
    },
    
    # Hindi - Output in Devanagari script
    "hi": {
        "whisper_lang": "hi",
        "prompt": "यह हिंदी भाषा है।",
        "description": "Hindi → Hindi"
    },
    # Hindi + English code-switching
    "hi-en": {
        "whisper_lang": "hi",
        "prompt": "This is a mix of Hindi and English. यह हिंदी और अंग्रेजी का मिश्रण है।",
        "description": "Hindi + English mixed"
    },
    
    # English only
    "en": {
        "whisper_lang": "en",
        "prompt": "",
        "description": "English → English"
    },
    
    # Auto-detect language
    "auto": {
        "whisper_lang": None,
        "prompt": "",
        "description": "Auto-detect language"
    }
}

# =========================
# HALLUCINATION FILTER
# =========================

# Known hallucination patterns from Whisper
HALLUCINATION_PATTERNS = [
    r"thank you for watching",
    r"thanks for watching",
    r"subscribe to",
    r"like and subscribe",
    r"see you next time",
    r"see you in the next",
    r"bye bye",
    r"goodbye",
    r"the end",
    r"music playing",
    r"\[music\]",
    r"\[applause\]",
    r"\[laughter\]",
    r"please subscribe",
    r"don't forget to",
    r"if you enjoyed",
    r"leave a comment",
    r"share this video",
    r"click the bell",
    r"notification",
    r"my video",
    r"this video",
    r"our channel",
    r"my channel",
]

def filter_hallucinations(text: str) -> str:
    """Filter common Whisper hallucinations - English only"""
    if not text:
        return ""
    
    # Only filter English hallucinations - don't filter Hindi/Malayalam
    # Check if text is primarily ASCII (English)
    if not text.isascii():
        # Non-ASCII = likely Hindi/Malayalam, don't filter
        return text
    
    text_lower = text.lower()
    
    # Check for hallucination patterns (English only)
    for pattern in HALLUCINATION_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            print(f"[FILTER] Blocked hallucination: '{text}'")
            return ""
    
    # Filter English repetitions only (like "hello hello hello hello")
    words = text_lower.split()
    if len(words) >= 4:
        for word in set(words):
            if len(word) > 3 and words.count(word) >= 5:  # 5+ repetitions
                print(f"[FILTER] Blocked English repetition: '{word}'")
                return ""
    
    return text


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language_mode: str = Form(default="ml-en")
):
    """
    Speech-to-Text transcription
    
    Output is in the SAME language as input:
    - Malayalam speech → Malayalam text
    - Hindi speech → Hindi text
    - English speech → English text
    - Mixed speech → Mixed text
    """
    start_time = time.time()
    
    # Save uploaded file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    
    try:
        # Get config (default to ml-en if unknown)
        config = LANGUAGE_CONFIG.get(language_mode, LANGUAGE_CONFIG["ml-en"])
        whisper_lang = config["whisper_lang"]
        prompt = config["prompt"]
        
        print(f"\n{'='*50}")
        print(f"Mode: {language_mode} | Lang: {whisper_lang or 'auto'}")
        
        # Transcribe with Faster Whisper - MATCHING OpenAI Whisper settings
        segments, info = model.transcribe(
            tmp_path,
            language=whisper_lang,
            task="transcribe",
            
            # Match OpenAI Whisper settings exactly
            beam_size=5,
            best_of=5,                           # ADDED - was missing!
            temperature=0.0,
            
            # Prompt for language recognition
            initial_prompt=prompt if prompt else None,
            
            # Prevent hallucination loops
            condition_on_previous_text=False,
            
            # BALANCED thresholds - same as OpenAI Whisper
            compression_ratio_threshold=2.4,     # Default (was 2.0 - too strict)
            log_prob_threshold=-1.0,             # Default (was -0.5 - too strict!)
            no_speech_threshold=0.6,             # Default (was 0.5)
            
            # Disable VAD - let Whisper handle naturally
            vad_filter=False,
            
            # No word timestamps
            word_timestamps=False,
            
            # REMOVED hallucination_silence_threshold - it was causing issues
        )
        
        # Collect all segments into text
        text_parts = []
        for segment in segments:
            text_parts.append(segment.text.strip())
        
        text = " ".join(text_parts).strip()
        detected_lang = info.language if info.language else (whisper_lang or "unknown")
        
        # POST-PROCESSING: Filter hallucinations on server side
        text = filter_hallucinations(text)
        
        processing_time = time.time() - start_time
        
        print(f"Detected: {detected_lang} | Time: {processing_time:.2f}s")
        print(f"Text: {text[:100] if text else '(empty)'}")
        
        return {
            "text": text,
            "language_mode": language_mode,
            "detected_language": detected_lang,
            "processing_time": round(processing_time, 3),
            "success": True
        }
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        
        return {
            "text": "",
            "language_mode": language_mode,
            "detected_language": "error",
            "processing_time": round(time.time() - start_time, 3),
            "success": False,
            "error": str(e)
        }
    finally:
        try:
            os.remove(tmp_path)
        except:
            pass


@app.get("/")
async def root():
    return {
        "status": "running",
        "model": MODEL_NAME,
        "device": device,
        "compute_type": compute_type,
        "engine": "faster-whisper",
        "supported_modes": list(LANGUAGE_CONFIG.keys()),
        "note": "Speech-to-Text - Output in same language as input"
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": True, "device": device, "engine": "faster-whisper"}
