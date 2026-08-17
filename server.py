#!/usr/bin/env python3
"""
server.py — Flask backend for the Voice AI web app.

Serves the voice UI (templates/index.html) and exposes one endpoint that
runs the full pipeline per turn:

    browser mic audio -> faster-whisper (STT)
                       -> OpenRouter / nvidia/nemotron-3-ultra-550b-a55b:free (LLM)
                       -> Chatterbox-Turbo (TTS)
                       -> audio back to the browser

Run:
    python -m pip install -r requirements.txt
    export OPENROUTER_API_KEY="sk-or-v1-..."
    python server.py
    # open http://localhost:5000
"""

import base64
import os
import tempfile

import requests
import torch
from flask import Flask, jsonify, render_template, request

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
SYSTEM_PROMPT = (
    "You are a helpful, friendly voice assistant. Keep replies short and "
    "conversational (1-3 sentences) since they will be spoken out loud."
)

API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    raise SystemExit("Set the OPENROUTER_API_KEY environment variable first.")

app = Flask(__name__)

# Model size for speech-to-text. "tiny.en" (~75MB) downloads fast and is good
# enough to confirm everything works; switch to "small.en" or "base.en" for
# better accuracy once you've verified the pipeline runs end to end.
WHISPER_MODEL_SIZE = "tiny.en"

print(f"Loading speech-to-text model (faster-whisper: {WHISPER_MODEL_SIZE})...", flush=True)
print("First run downloads the model from Hugging Face — this can take a", flush=True)
print("minute or two with no visible progress in some terminals. Sitting on", flush=True)
print("this line is normal; it's not necessarily stuck.", flush=True)
from faster_whisper import WhisperModel  # noqa: E402

whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
print("Speech-to-text model loaded.", flush=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading text-to-speech model (Chatterbox-Turbo) on {DEVICE}...", flush=True)
print("This also downloads on first run (~350M params) — same story, be patient.", flush=True)
from chatterbox.tts_turbo import ChatterboxTurboTTS  # noqa: E402

tts_model = ChatterboxTurboTTS.from_pretrained(device=DEVICE)
print("Text-to-speech model loaded. Starting server...", flush=True)

import torchaudio as ta  # noqa: E402

# Single in-memory conversation — fine for a personal, single-user local app.
history = [{"role": "system", "content": SYSTEM_PROMPT}]


def transcribe(path: str) -> str:
    segments, _info = whisper_model.transcribe(path, language="en", vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments).strip()


def ask_llm() -> str:
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {"model": OPENROUTER_MODEL, "messages": history}
    resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=90)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def synthesize(text: str) -> bytes:
    wav = tts_model.generate(text)
    tmp_path = os.path.join(tempfile.gettempdir(), "voice_ai_reply.wav")
    ta.save(tmp_path, wav, tts_model.sr)
    with open(tmp_path, "rb") as f:
        return f.read()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/converse", methods=["POST"])
def converse():
    audio_file = request.files.get("audio")
    if not audio_file:
        return jsonify(error="No audio received"), 400

    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        user_text = transcribe(tmp_path)
    finally:
        os.remove(tmp_path)

    if not user_text:
        return jsonify(error="Didn't catch that — try again"), 422

    history.append({"role": "user", "content": user_text})
    reply_text = ask_llm()
    history.append({"role": "assistant", "content": reply_text})

    audio_bytes = synthesize(reply_text)
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

    return jsonify(user_text=user_text, reply_text=reply_text, audio_b64=audio_b64)


@app.route("/api/reset", methods=["POST"])
def reset():
    history[:] = [{"role": "system", "content": SYSTEM_PROMPT}]
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
