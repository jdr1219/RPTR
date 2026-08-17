#!/usr/bin/env python3
"""
raptor_assistant.py — "Raptor" (RPTR): always-listening voice AI.

WINDOWS TEST BUILD. Wake word runs locally via openWakeWord — free, open
source, no account needed. (Switched from Picovoice Porcupine after it
turned out Picovoice now requires a business account with no personal/
non-commercial tier at all.)

Heads up for later: openWakeWord's own maintainer says it ISN'T fast
enough for the actual target hardware (Seeed XIAO ESP32-S3) — their FAQ
notes it can take several seconds to process one 80ms audio frame on that
chip, which is useless for real-time wake word. For the eventual embedded
build, use microWakeWord instead (github.com/kahrendt/microWakeWord) — it's
purpose-built for microcontrollers and is what Home Assistant's own
ESP32-S3 voice devices actually use. This script exists to validate the
STT -> LLM -> TTS pipeline and the overall wake-word flow on a PC before
that port — not to be the final on-device engine.

NOTE on the wake word: WAKEWORD_MODEL now defaults to "hey_raptor". You'll
need to train that yourself via openWakeWord's Colab notebook (linked from
their GitHub README) — several people report it's fragile right now, so
until you've done that, this script automatically falls back to the
pretrained "hey_jarvis" model (zero training) so it still runs. Once you
have hey_raptor.onnx, drop it next to this script and it's picked up
automatically. Tip: two-word phrases ("Hey Raptor") test more reliably
than single words.

Conversation flow: after answering, Raptor keeps listening for up to
FOLLOWUP_WINDOW_SECONDS without needing the wake word again — so you can
ask a follow-up naturally. It drops back to requiring "Hey Raptor" either
after that window passes with no speech, or as soon as you say something
that sounds like you're done (a hard-coded list of phrases like "thanks",
"that's all", "bye" — see END_PHRASES). Conversation history persists for
the whole run (not just one wake-word cycle), trimmed to the most recent
MAX_HISTORY_MESSAGES turns so a long session doesn't grow the request
forever.

Pipeline:
    "Hey Raptor" (openWakeWord, on-device)
        -> record until you stop talking (energy-based cutoff)
        -> Groq Whisper API            — speech-to-text
        -> OpenRouter Nemotron 3 Nano Omni (free) — reply text
        -> Fish Audio (s2.1-pro-free)  — text-to-speech, free/unlimited
                                          under fair use
        -> play it back
        -> keep listening for a follow-up, or fall back to the wake word

Setup:
    python -m pip install -r requirements.txt
    setx GROQ_API_KEY "..."
    setx OPENROUTER_API_KEY "..."
    setx FISH_AUDIO_API_KEY "..."
    (open a new terminal after setx, or $env:VAR="..." for this session only)
    python raptor_assistant.py

SECURITY NOTE: set these as real environment variables, never hardcode
keys into this file or paste them into a doc/chat you share a link to —
link-preview scrapers (Slack, Discord, iMessage, Google's own OG-tag
previews...) can leak plaintext secrets embedded in a shared page.
"""

import array
import os
import sys
import tempfile
import wave

import numpy as np
import openwakeword
import requests
import sounddevice as sd
from openwakeword.model import Model

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Looks for a custom-trained "hey_raptor.onnx" file next to this script.
# If you haven't trained one yet, this automatically falls back to the
# pretrained "hey_jarvis" model (ships with openWakeWord, zero training)
# so the assistant still runs — see the console message at startup for
# instructions on training the real "Hey Raptor" model.
WAKEWORD_MODEL = os.environ.get("RAPTOR_WAKEWORD_MODEL", "hey_raptor")
WAKEWORD_THRESHOLD = float(os.environ.get("RAPTOR_WAKEWORD_THRESHOLD", "0.5"))

# How many past turns (user+assistant pairs) to keep sending to the LLM.
# Keeps a long helmet session from growing the request forever.
MAX_HISTORY_MESSAGES = 20

# After answering, Raptor keeps listening for a follow-up WITHOUT needing
# the wake word again, for up to this many seconds. Say nothing for that
# long, or say something like "thanks" / "that's all" / "bye", and it
# drops back to requiring "Hey Raptor" before the next question.
FOLLOWUP_WINDOW_SECONDS = 6.0
END_PHRASES = (
    "bye", "goodbye", "good bye", "thank you", "thanks", "thanks raptor",
    "that's all", "that is all", "nothing else", "that's it", "no that's all",
    "no thats all", "stop", "never mind",
)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
FISH_AUDIO_API_KEY = os.environ.get("FISH_AUDIO_API_KEY")

# s2.1-pro-free is Fish Audio's free, unlimited-under-fair-use TTS model.
FISH_AUDIO_MODEL = os.environ.get("RAPTOR_TTS_MODEL", "s2.1-pro-free")
# Your Fish Audio voice/model ID (reference_id). Override with the
# RAPTOR_TTS_VOICE_ID env var if you want to switch voices later.
FISH_AUDIO_VOICE_ID = os.environ.get("RAPTOR_TTS_VOICE_ID", "991bb903cd104454a4a7e1bb99a1655d")

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_STT_MODEL = "whisper-large-v3-turbo"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"

FISH_AUDIO_TTS_URL = "https://api.fish.audio/v1/tts"

SYSTEM_PROMPT = (
    "You are Raptor, a sharp, helpful voice assistant. Keep replies short "
    "(1-2 sentences) and easy to follow since they'll be spoken out loud."
)

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80ms at 16kHz — openWakeWord's native frame size
MAX_RECORD_SECONDS = 10
SILENCE_HANG_SECONDS = 1.0
CALIBRATION_FRAMES = 5

RECORDING_PATH = os.path.join(tempfile.gettempdir(), "raptor_command.wav")

for _name, _val in [
    ("GROQ_API_KEY", GROQ_API_KEY),
    ("OPENROUTER_API_KEY", OPENROUTER_API_KEY),
    ("FISH_AUDIO_API_KEY", FISH_AUDIO_API_KEY),
]:
    if not _val:
        sys.exit(f"Set the {_name} environment variable first.")

# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def frame_rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))


def read_frame(stream: sd.InputStream) -> np.ndarray:
    data, _overflow = stream.read(FRAME_SAMPLES)
    return data[:, 0]  # mono


def record_command(stream: sd.InputStream, max_wait_seconds: float = MAX_RECORD_SECONDS) -> bool:
    """Records to RECORDING_PATH until the user stops talking. Returns False
    if nothing but ambient noise was captured within max_wait_seconds —
    either a false wake-word trigger, or (for follow-ups) the user simply
    didn't say anything else."""
    frame_ms = 1000 * FRAME_SAMPLES / SAMPLE_RATE
    silence_frames_needed = int(SILENCE_HANG_SECONDS * 1000 / frame_ms)
    max_frames = int(max_wait_seconds * 1000 / frame_ms)

    calib_levels = [frame_rms(read_frame(stream)) for _ in range(CALIBRATION_FRAMES)]
    threshold = max(sum(calib_levels) / len(calib_levels) * 2.5, 150)

    samples = array.array("h")
    speaking = False
    silence_run = 0
    for _ in range(max_frames):
        frame = read_frame(stream)
        samples.extend(frame.tolist())
        level = frame_rms(frame)

        if level > threshold:
            speaking = True
            silence_run = 0
        elif speaking:
            silence_run += 1
            if silence_run >= silence_frames_needed:
                break

    if not speaking:
        return False

    with wave.open(RECORDING_PATH, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(samples.tobytes())
    return True


def conversation_should_end(user_text: str) -> bool:
    """Heuristic for 'this sounds like the end of the conversation' — a
    quick keyword check, not a model call, so it's instant and free."""
    t = user_text.strip().lower().rstrip(".!?")
    return any(t == p or t.endswith(p) for p in END_PHRASES)


def trim_history(history: list) -> None:
    """Keeps the system prompt plus the most recent MAX_HISTORY_MESSAGES
    messages, in place, so a long session doesn't grow the request forever."""
    if len(history) > MAX_HISTORY_MESSAGES + 1:
        history[:] = [history[0]] + history[-MAX_HISTORY_MESSAGES:]


def transcribe() -> str:
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
    with open(RECORDING_PATH, "rb") as f:
        files = {"file": ("command.wav", f, "audio/wav")}
        data = {"model": GROQ_STT_MODEL, "language": "en"}
        resp = requests.post(GROQ_STT_URL, headers=headers, files=files, data=data, timeout=30)
    resp.raise_for_status()
    return resp.json().get("text", "").strip()


def ask_llm(history: list) -> str:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {"model": OPENROUTER_MODEL, "messages": history}
    resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def speak(text: str) -> None:
    headers = {
        "Authorization": f"Bearer {FISH_AUDIO_API_KEY}",
        "Content-Type": "application/json",
        "model": FISH_AUDIO_MODEL,
    }
    payload = {
        "text": text,
        "format": "wav",
        "latency": "low",  # trades a little prosody smoothness for speed
    }
    if FISH_AUDIO_VOICE_ID:
        payload["reference_id"] = FISH_AUDIO_VOICE_ID

    resp = requests.post(
        FISH_AUDIO_TTS_URL, headers=headers, json=payload, timeout=60, stream=True
    )
    resp.raise_for_status()

    # Stream straight into playback instead of waiting for the whole file to
    # land on disk first — generation time doesn't change, but this is what
    # actually cuts how long it FEELS like it takes.
    chunk_iter = resp.iter_content(chunk_size=4096)

    header = b""
    for chunk in chunk_iter:
        header += chunk
        if len(header) >= 44:
            break

    if len(header) < 44:
        return  # empty response — nothing to play

    num_channels = int.from_bytes(header[22:24], "little") or 1
    sample_rate = int.from_bytes(header[24:28], "little") or 24000
    bits_per_sample = int.from_bytes(header[34:36], "little") or 16
    dtype = {8: "int8", 16: "int16", 32: "int32"}.get(bits_per_sample, "int16")

    out_stream = sd.RawOutputStream(samplerate=sample_rate, channels=num_channels, dtype=dtype)
    out_stream.start()
    try:
        leftover = header[44:]
        if leftover:
            out_stream.write(leftover)
        for chunk in chunk_iter:
            if chunk:
                out_stream.write(chunk)
    finally:
        out_stream.stop()
        out_stream.close()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def resolve_wakeword_model() -> tuple[str, str]:
    """Returns (model_path_or_name, prediction_key). Uses a custom-trained
    'hey_raptor.onnx' next to this script if present; otherwise falls back
    to the pretrained 'hey_jarvis' model and explains how to get the real
    one."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    custom_path = os.path.join(script_dir, f"{WAKEWORD_MODEL}.onnx")

    if WAKEWORD_MODEL == "hey_raptor" and not os.path.exists(custom_path):
        print(
            f'No custom "{WAKEWORD_MODEL}.onnx" found next to this script — '
            'falling back to the pretrained "hey_jarvis" model for now.'
        )
        print(
            'To get a real "Hey Raptor" wake word: train it at openWakeWord\'s '
            "Colab notebook (linked from github.com/dscripka/openWakeWord), "
            f'download the .onnx file, name it "{WAKEWORD_MODEL}.onnx", and '
            "put it in this same folder — it'll be picked up automatically "
            "next run."
        )
        return "hey_jarvis", "hey_jarvis"

    if os.path.exists(custom_path):
        return custom_path, WAKEWORD_MODEL

    return WAKEWORD_MODEL, WAKEWORD_MODEL


def handle_turn(user_text: str, history: list) -> str:
    print(f"You said: {user_text}")
    history.append({"role": "user", "content": user_text})
    trim_history(history)
    reply_text = ask_llm(history)
    history.append({"role": "assistant", "content": reply_text})
    trim_history(history)
    print(f"Raptor: {reply_text}")
    speak(reply_text)
    return reply_text


def main():
    print("Loading openWakeWord models (downloads on first run only)...")
    openwakeword.utils.download_models()
    model_arg, prediction_key = resolve_wakeword_model()
    oww = Model(wakeword_models=[model_arg])

    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    wake_phrase = prediction_key.replace("_", " ").title()

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=FRAME_SAMPLES
    ) as stream:
        print(f'Raptor is listening for "{wake_phrase}"...')
        try:
            while True:
                frame = read_frame(stream)
                prediction = oww.predict(frame)
                score = prediction.get(prediction_key, 0.0)

                if score < WAKEWORD_THRESHOLD:
                    continue

                print("Wake word detected — listening for your command...")

                # First turn after the wake word: wait the full window.
                # Follow-up turns: wait a shorter window before giving up
                # and dropping back to requiring the wake word again.
                waiting_seconds = MAX_RECORD_SECONDS
                in_conversation = True

                while in_conversation:
                    got_speech = record_command(stream, max_wait_seconds=waiting_seconds)

                    if not got_speech:
                        print("(no follow-up heard — back to waiting for the wake word)")
                        break

                    try:
                        user_text = transcribe()
                        if not user_text:
                            print("(couldn't make that out)")
                            break

                        reply_text = handle_turn(user_text, history)

                        if conversation_should_end(user_text):
                            print("(sounds like that's it — back to waiting for the wake word)")
                            in_conversation = False
                        else:
                            print("(still listening — keep talking, or stay quiet to end)")
                            waiting_seconds = FOLLOWUP_WINDOW_SECONDS
                    except requests.RequestException as e:
                        print(f"API error: {e}")
                        in_conversation = False

                print(f'\nRaptor is listening for "{wake_phrase}"...')
        except KeyboardInterrupt:
            print("\nBye!")


if __name__ == "__main__":
    main()
