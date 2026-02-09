#!/usr/bin/env python3
"""
server.py - Whisper Speech-to-Text Server (No Translation)

Features:
- Real-time speech recognition
- Output in SAME language as input (Malayalam, Hindi, English)
- GPU acceleration with large-v2 model
- Optimized for accuracy

Run with:
  uvicorn server:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import whisper
import torch
import tempfile
import shutil
import os
import time

app = FastAPI(title="Whisper Speech-to-Text Server", version="2.0")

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
print(f"{'='*60}")
print(f"Whisper Speech-to-Text Server")
print(f"{'='*60}")
print(f"Device: {device}")

if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Load large-v2 for best accuracy with Indian languages
MODEL_NAME = "large-v2"
print(f"\nLoading model: {MODEL_NAME}...")
model = whisper.load_model(MODEL_NAME, device=device)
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

import re

# Known hallucination patterns from Whisper
HALLUCINATION_PATTERNS = [
    # Common English hallucinations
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
    """Filter common Whisper hallucinations"""
    if not text:
        return ""
    
    original = text
    
    # Check for hallucination patterns (case insensitive)
    text_lower = text.lower()
    for pattern in HALLUCINATION_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            print(f"[FILTER] Blocked hallucination pattern: '{pattern}' in '{text}'")
            return ""
    
    # Filter repeated words/phrases (like "my turf, my turf, my turf")
    words = text.split()
    if len(words) >= 4:
        # Check for same phrase repeated more than twice
        for i in range(len(words) - 3):
            phrase = " ".join(words[i:i+2])
            count = text.lower().count(phrase.lower())
            if count >= 3:
                print(f"[FILTER] Blocked repetition: '{phrase}' repeated {count}x")
                return ""
    
    # Filter if text is too short but has common noise patterns
    if len(text) < 5 and text.lower() in ["you", "the", "i", "a", "to", "and"]:
        print(f"[FILTER] Blocked noise word: '{text}'")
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
        
        # Transcribe with BALANCED settings (not too strict)
        result = model.transcribe(
            tmp_path,
            language=whisper_lang,
            task="transcribe",
            temperature=0.0,                     # Deterministic - no randomness
            beam_size=5,                         # Good accuracy
            best_of=5,                           # Multiple samples
            fp16=(device == "cuda"),             # GPU optimization
            condition_on_previous_text=False,    # DISABLED - prevents hallucination loops
            initial_prompt=prompt,               # Help with language recognition
            verbose=False,
            
            # BALANCED THRESHOLDS (not too strict)
            compression_ratio_threshold=2.4,     # Default value
            logprob_threshold=-1.0,              # DEFAULT - was too strict at -0.3
            no_speech_threshold=0.6              # DEFAULT - was too strict at 0.4
        )
        
        text = result.get("text", "").strip()
        detected_lang = result.get("language", whisper_lang or "unknown")
        
        # POST-PROCESSING: Filter hallucinations on server side
        text = filter_hallucinations(text)
        
        processing_time = time.time() - start_time
        
        print(f"Detected: {detected_lang} | Time: {processing_time:.2f}s")
        print(f"Text: {text[:100]}")
        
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
        "supported_modes": list(LANGUAGE_CONFIG.keys()),
        "note": "Speech-to-Text - Output in same language as input"
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": True, "device": device}
