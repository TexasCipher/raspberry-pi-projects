from flask import Flask, request, jsonify, render_template
import http.client
from io import BytesIO
import ipaddress
import os
import json
import re
from threading import Lock
import wave

import generate

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


@app.before_request
def protect_local_server():
    try:
        local_peer = ipaddress.ip_address(request.remote_addr).is_loopback
    except ValueError:
        local_peer = False
    if not local_peer or not re.fullmatch(
        r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?",
        request.host,
        re.IGNORECASE,
    ):
        return jsonify({"error": "Only local access is allowed"}), 403

    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("Origin")
        if origin and origin != request.host_url.rstrip("/"):
            return jsonify({"error": "Cross-origin requests are not allowed"}), 403
        if request.headers.get("X-BrainAI-Request") != "1":
            return jsonify({"error": "Missing request protection header"}), 403


@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; "
        "base-uri 'none'; form-action 'self'"
    )
    return response


@app.errorhandler(413)
def request_too_large(error):
    return jsonify({"error": "Request exceeds the 10 MiB limit"}), 413

# Simple in-memory state with file-backed persistence
STATE_FILE = "chat_state.json"
state_lock = Lock()
ollama_chat_lock = Lock()
OLLAMA_MODEL = "llama3.2:3b"
if os.path.exists(STATE_FILE):
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        state = json.load(f)
else:
    state = {"history": []}


def save_state():
    with state_lock:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)


@app.route("/")
def index():
    return render_template("index.html")


def ollama_reply(messages):
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=300)
    try:
        connection.request(
            "POST", "/api/chat",
            body=json.dumps({
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"num_predict": 256},
            }),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status == 404:
            raise RuntimeError(f"Ollama model not found. Run: ollama pull {OLLAMA_MODEL}")
        if response.status != 200:
            raise RuntimeError(f"Ollama returned HTTP {response.status}; check the Ollama logs.")
        data = json.loads(response.read())
        text = data["message"]["content"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty Ollama response")
        return text.strip()
    finally:
        connection.close()


def chat_with_ollama(user):
    with ollama_chat_lock:
        with state_lock:
            history = list(state.get("history", [])[-6:])
        messages = [
            {"role": msg["role"], "content": msg["text"]}
            for msg in history
            if msg.get("role") in ("user", "assistant") and isinstance(msg.get("text"), str)
        ]
        messages.append({"role": "user", "content": user})
        try:
            text = ollama_reply(messages)
        except (OSError, TimeoutError):
            app.logger.exception("Ollama connection failed")
            return jsonify({"error": "Cannot reach Ollama. Start Ollama and try again."}), 503
        except RuntimeError as error:
            app.logger.warning("Ollama request failed: %s", error)
            return jsonify({"error": str(error)}), 503
        except (ValueError, KeyError, TypeError, http.client.HTTPException):
            app.logger.exception("Invalid Ollama response")
            return jsonify({"error": "Ollama returned an invalid response; check its logs."}), 502

        with state_lock:
            state.setdefault("history", []).extend([
                {"role": "user", "text": user},
                {"role": "assistant", "text": text},
            ])
        save_state()
        return jsonify({"reply": text})


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Expected a JSON object"}), 400
    user = data.get("message", "")
    model = data.get("model", "distilgpt2")
    device = data.get("device", "cpu")
    dry = data.get("dry_run", True)

    if not isinstance(user, str) or not user.strip():
        return jsonify({"error": "Message must be a non-empty string"}), 400

    provider = data.get("provider")
    if provider == "ollama":
        return chat_with_ollama(user.strip())
    if provider is not None:
        return jsonify({"error": "Unknown chat provider"}), 400

    # Append to history
    with state_lock:
        state.setdefault("history", []).append({"role": "user", "text": user})

    # Build pipeline (reuse simple configuration)
    p, dev = generate.init_pipeline(model=model, device_opt=device, dry_run=dry)

    # Build prompt by including last few turns
    history = state.get("history", [])
    last_turns = []
    # include up to last 6 messages
    for msg in history[-6:]:
        prefix = "User: " if msg["role"] == "user" else "AI: "
        last_turns.append(prefix + msg["text"])

    prompt = "\n".join(last_turns) + "\nAI:"

    out = generate.generate_text(
        p,
        prompt,
        max_new_tokens=int(data.get("max_new_tokens", 120)),
        do_sample=not data.get("no_sample", False),
        temperature=float(data.get("temperature", 0.8)),
        top_k=int(data.get("top_k", 0)),
        top_p=float(data.get("top_p", 0.92)),
        repetition_penalty=float(data.get("repetition_penalty", 1.15)),
        num_return_sequences=int(data.get("num_return_sequences", 1)),
    )

    try:
        text = out[0].get("generated_text") if isinstance(out[0], dict) else str(out[0])
    except Exception:
        text = str(out)

    # Save assistant reply
    with state_lock:
        state.setdefault("history", []).append({"role": "assistant", "text": text.strip()})
    save_state()

    return jsonify({"reply": text.strip()})


@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    """Accepts form-data file upload (wav) or raw bytes and returns transcription.

    Requires a VOSK model present at env VOSK_MODEL_PATH or ./models/vosk-model-small-en-us-0.15
    """
    # check model path
    model_path = os.environ.get("VOSK_MODEL_PATH", "models/vosk-model-small-en-us-0.15")
    if not os.path.exists(model_path):
        return jsonify({"error": "VOSK model not found", "model_path": model_path, "hint": "Download a small model and set VOSK_MODEL_PATH"}), 400

    # get audio bytes
    f = None
    if "file" in request.files:
        f = request.files["file"].read()
    else:
        f = request.get_data()

    if not f:
        return jsonify({"error": "no audio provided"}), 400

    try:
        with wave.open(BytesIO(f), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
                return jsonify({"error": "Audio must be mono 16-bit PCM WAV"}), 400
            from vosk import Model, KaldiRecognizer

            model = Model(model_path)
            rec = KaldiRecognizer(model, wf.getframerate())
            results = []
            while True:
                data = wf.readframes(4000)
                if not data:
                    break
                if rec.AcceptWaveform(data):
                    results.append(json.loads(rec.Result()).get("text", ""))
            results.append(json.loads(rec.FinalResult()).get("text", ""))
            return jsonify({"text": " ".join(r for r in results if r)})
    except (wave.Error, EOFError):
        return jsonify({"error": "Invalid WAV audio"}), 400
    except Exception:
        app.logger.exception("Transcription failed")
        return jsonify({"error": "Transcription failed; check the server logs"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
