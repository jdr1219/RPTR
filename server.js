// server.js — local Node.js host for the Raptor status UI.
//
// Serves the floating-bubble status page and a tiny JSON API. The actual
// assistant (mic, wake word, STT, LLM, TTS) runs separately as
// raptor_worker.py, which POSTs its state here after every transition —
// this server just holds the latest state in memory and hands it to the
// browser on request.
//
// Run:
//   npm install
//   npm start
//   # open http://localhost:3000
//
// Then, in a second terminal, start the actual assistant:
//   python -m pip install -r requirements.txt
//   $env:GROQ_API_KEY="..."
//   $env:OPENROUTER_API_KEY="..."
//   $env:FISH_AUDIO_API_KEY="..."
//   python raptor_worker.py

const express = require("express");
const path = require("path");

const app = express();
const PORT = process.env.PORT || 3000;

app.use(express.json());
app.use(express.static(path.join(__dirname, "public")));

let state = {
  state: "idle", // idle | listening | thinking | speaking
  wake_phrase: "",
  last_user_text: "",
  last_reply_text: "",
  worker_connected: false,
  last_update_at: null,
};

// Browser polls this.
app.get("/status", (req, res) => {
  // If the Python worker hasn't checked in for a while, surface that in
  // the UI instead of silently showing stale "idle".
  const staleMs = state.last_update_at ? Date.now() - state.last_update_at : null;
  res.json({
    ...state,
    worker_connected: staleMs !== null && staleMs < 5000,
  });
});

// raptor_worker.py posts state changes here.
app.post("/update", (req, res) => {
  state = { ...state, ...req.body, last_update_at: Date.now() };
  res.json({ ok: true });
});

app.listen(PORT, () => {
  console.log(`Raptor UI running at http://localhost:${PORT}`);
  console.log("Waiting for raptor_worker.py to connect...");
});
