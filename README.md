# Wave — voice AI for the helmet

Always-listening ("Hey Wave") voice assistant for a Raspberry Pi Zero 2W.
Everything except the wake word runs in the cloud, so the Pi only ever
does: record → 3 small HTTP calls → play a WAV file back.

## 1. Hardware

- Raspberry Pi Zero 2W
- I2S MEMS microphone breakout (e.g. Adafruit SPH0645 / ICS-43434)
- I2S Class-D amp + small speaker (e.g. Adafruit MAX98357A + a 3-4Ω speaker)
- Optional: a WS2812/NeoPixel ring for the halo glow

Both the mic and amp use the same three I2S signal pins (BCLK, LRCLK, and
DATA — DOUT from the mic, DIN to the amp) plus power and ground. Follow the
current wiring diagram on whichever exact boards you buy — pinouts
occasionally shift between board revisions, so I'd rather point you at the
manufacturer's live guide than give you pin numbers that might be stale by
the time you're wiring it.

## 2. OS audio setup

1. Enable I2S: `sudo raspi-config` → Interface Options → I2S → enable. Reboot.
2. Add the device-tree overlay for your specific mic and amp boards to
   `/boot/firmware/config.txt` (or `/boot/config.txt` on older Raspberry Pi
   OS). This is the one step I'd rather you follow live from the current
   Adafruit/Seeed guide for your exact boards rather than trust a snippet
   here — overlay names have changed across Pi OS releases and getting this
   wrong is the most common source of silent failures.
3. Test **before** touching Python:
   ```bash
   arecord -D plughw:0,0 -f S16_LE -r 16000 -d 3 test.wav   # record 3s
   aplay test.wav                                            # play it back
   ```
   Get this working first. If `arecord`/`aplay` can't hear or play audio,
   the Python script won't either — fix it at this layer.
4. Once you know your working device, list all audio devices Python can see:
   ```python
   from pvrecorder import PvRecorder
   for i, d in enumerate(PvRecorder.get_available_devices()):
       print(i, d)
   ```
   Set `WAVE_AUDIO_DEVICE_INDEX` (input) and `WAVE_AUDIO_OUTPUT_DEVICE`
   (output, e.g. `plughw:0,0`) env vars if the defaults don't pick the
   right one.

## 3. Install

```bash
python -m pip install -r requirements.txt
```

## 4. API keys (4 total)

| Service | Used for | Cost |
|---|---|---|
| [console.picovoice.ai](https://console.picovoice.ai) | wake word | Free (personal tier) |
| [console.groq.com](https://console.groq.com) | speech-to-text | Free tier — 2,000 requests/day |
| [openrouter.ai/keys](https://openrouter.ai/keys) | the reply text | Free (`nvidia/nemotron-3-ultra-550b-a55b:free`) |
| [fal.ai/dashboard/keys](https://fal.ai/dashboard/keys) | text-to-speech (Chatterbox-Turbo) | **Paid** — ~$0.02 per 1,000 characters, prepaid credits |

The fal.ai TTS step is the only one that costs real money — but it's cheap:
a short spoken reply (~100 characters) costs roughly $0.002. A day of heavy
use is still well under a dollar. Just know it's not free like the other
three.

## 5. Train the wake word

1. Sign up at [console.picovoice.ai](https://console.picovoice.ai) (free).
2. Go to Porcupine → type `Hey Wave` → select **Raspberry Pi** as the
   target platform → train and download the `.ppn` file.
3. Copy it onto the Pi and point `WAVE_WAKEWORD_PATH` at it (or just name
   it `Hey-Wave_raspberry-pi.ppn` and keep it next to the script — that's
   the default).

## 6. Run it

```bash
export PICOVOICE_ACCESS_KEY="..."
export GROQ_API_KEY="..."
export OPENROUTER_API_KEY="..."
export FAL_KEY="..."
python wave_assistant.py
```

Say "Hey Wave," wait for it to start listening, ask your question, then
stop talking — it cuts off automatically after about a second of silence.

## 7. About riding conditions

Given this is going on a helmet for actual ATV riding, test the wake word
and the silence cutoff outdoors with the engine running before you trust
it — wind and engine noise are a much harder test than a quiet room, and
you may need to increase the wake word sensitivity or the silence
threshold in `record_command()` once you see how it performs in practice.

## 8. Optional: the halo LEDs

`ENABLE_LEDS` is `False` by default. Once you've wired up a WS2812 ring,
write a small `halo_leds.py` next to `wave_assistant.py` with a
`set_state(state)` function (`state` will be one of `"idle"`, `"listening"`,
`"thinking"`, `"speaking"`) that drives the ring however you like, then
flip `ENABLE_LEDS = True`. The main script already calls it at every state
change — happy to write this module once you've picked your ring and can
tell me how many LEDs it has.
