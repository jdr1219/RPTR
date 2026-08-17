#!/usr/bin/env python3
"""
raptor_worker.py — the actual Raptor assistant (mic, wake word, STT, LLM,
TTS). Runs standalone; POSTs its state to the Node.js UI server after every
transition so the browser can show it, but works fine with the UI closed
or not running at all — the assistant itself never depends on Node.

Why this is split into two processes: openWakeWord and the audio capture
libraries this relies on are Python-only — there's no free/local Node.js
equivalent (the only Node-native wake-word SDK is Picovoice's, which needs
the business account you already hit a wall on). So Node hosts the UI,
Python does the actual listening.

Run (in a second terminal, after `npm start` is already running):
    python -m pip install -r requirements.txt
    $env:GROQ_API_KEY="..."
    $env:OPENROUTER_API_KEY="..."
    $env:FISH_AUDIO_API_KEY="..."
    python raptor_worker.py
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
# Config — same as raptor_assistant.py
# ---------------------------------------------------------------------------

WAKEWORD_MODEL = os.environ.get("RAPTOR_WAKEWORD_MODEL", "hey_raptor")
WAKEWORD_THRESHOLD = float(os.environ.get("RAPTOR_WAKEWORD_THRESHOLD", "0.5"))

MAX_HISTORY_MESSAGES = 20
FOLLOWUP_WINDOW_SECONDS = 6.0
END_PHRASES = (
    "bye", "goodbye", "good bye", "thank you", "thanks", "thanks raptor",
    "that's all", "that is all", "nothing else", "that's it", "no that's all",
    "no thats all", "stop", "never mind",
)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
FISH_AUDIO_API_KEY = os.environ.get("FISH_AUDIO_API_KEY")

FISH_AUDIO_MODEL = os.environ.get("RAPTOR_TTS_MODEL", "s2.1-pro-free")
FISH_AUDIO_VOICE_ID = os.environ.get("RAPTOR_TTS_VOICE_ID", "991bb903cd104454a4a7e1bb99a1655d")

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_STT_MODEL = "whisper-large-v3-turbo"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"

FISH_AUDIO_TTS_URL = "https://api.fish.audio/v1/tts"

# The Node.js UI server from server.js. Purely cosmetic — if it's not
# running, the assistant still works, it just has no browser display.
NODE_UI_URL = os.environ.get("RAPTOR_UI_URL", "http://localhost:3000")

SYSTEM_PROMPT = (
    "You are Raptor, a sharp, helpful voice assistant. Keep replies short "
    "(1-2 sentences) and easy to follow since they'll be spoken out loud."
)

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280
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
# Reporting state to the Node UI (best-effort — never blocks the assistant)
# ---------------------------------------------------------------------------

def set_state(**kwargs) -> None:
    if "state" in kwargs:
        print(f"[{kwargs['state']}]", *[f"{k}={v}" for k, v in kwargs.items() if k != "state"])
    try:
        requests.post(f"{NODE_UI_URL}/update", json=kwargs, timeout=1.5)
    except requests.RequestException as e:
        # UI is optional — this never stops the assistant — but silently
        # swallowing it makes "why isn't the UI updating" impossible to
        # debug, so surface it plainly.
        print(f"  (couldn't reach UI server at {NODE_UI_URL}: {e})")


# ---------------------------------------------------------------------------
# Pipeline steps — identical to raptor_assistant.py
# ---------------------------------------------------------------------------

def frame_rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))


def read_frame(stream: sd.InputStream) -> np.ndarray:
    data, _overflow = stream.read(FRAME_SAMPLES)
    return data[:, 0]


def record_command(stream: sd.InputStream, max_wait_seconds: float = MAX_RECORD_SECONDS) -> bool:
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
    t = user_text.strip().lower().rstrip(".!?")
    return any(t == p or t.endswith(p) for p in END_PHRASES)


def trim_history(history: list) -> None:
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
    # arrive and land on disk first — generation time doesn't change, but
    # this is what actually cuts how long it FEELS like it takes, since
    # audio starts as soon as the first bytes show up.
    chunk_iter = resp.iter_content(chunk_size=4096)

    header = b""
    for chunk in chunk_iter:
        header += chunk
        if len(header) >= 44:
            break

    if len(header) < 44:
        return  # empty response — nothing to play

    # Standard 44-byte PCM WAV header — enough to read format without a
    # full parser.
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


def resolve_wakeword_model() -> tuple[str, str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    custom_path = os.path.join(script_dir, f"{WAKEWORD_MODEL}.onnx")

    if WAKEWORD_MODEL == "hey_raptor" and not os.path.exists(custom_path):
        print(
            f'No custom "{WAKEWORD_MODEL}.onnx" found — falling back to the '
            'pretrained "hey_jarvis" model. Train "Hey Raptor" via '
            "openWakeWord's Colab notebook and drop the .onnx file here "
            "when it's ready."
        )
        return "hey_jarvis", "hey_jarvis"

    if os.path.exists(custom_path):
        return custom_path, WAKEWORD_MODEL

    return WAKEWORD_MODEL, WAKEWORD_MODEL


def handle_turn(user_text: str, history: list) -> str:
    set_state(state="thinking", last_user_text=user_text)
    history.append({"role": "user", "content": user_text})
    trim_history(history)
    reply_text = ask_llm(history)
    history.append({"role": "assistant", "content": reply_text})
    trim_history(history)

    set_state(state="speaking", last_reply_text=reply_text)
    speak(reply_text)
    return reply_text


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    print("Loading openWakeWord models (downloads on first run only)...")
    openwakeword.utils.download_models()
    model_arg, prediction_key = resolve_wakeword_model()
    oww = Model(wakeword_models=[model_arg])

    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    wake_phrase = prediction_key.replace("_", " ").title()
    set_state(state="idle", wake_phrase=wake_phrase)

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
                set_state(state="listening")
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

                        handle_turn(user_text, history)

                        if conversation_should_end(user_text):
                            print("(sounds like that's it — back to waiting for the wake word)")
                            in_conversation = False
                        else:
                            print("(still listening — keep talking, or stay quiet to end)")
                            set_state(state="listening")
                            waiting_seconds = FOLLOWUP_WINDOW_SECONDS
                    except requests.RequestException as e:
                        print(f"API error: {e}")
                        in_conversation = False

                set_state(state="idle")
                print(f'\nRaptor is listening for "{wake_phrase}"...')
        except KeyboardInterrupt:
            print("\nBye!")


if __name__ == "__main__":
    main()
