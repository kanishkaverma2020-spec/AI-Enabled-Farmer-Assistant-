"""
Kisan Mitra - independent web app (Flask)
AI providers (set the key(s) as environment variables on the SERVER, never in HTML):
  GEMINI_API_KEY  -> Google Gemini (tried first, has a free tier)
  HF_TOKEN        -> Hugging Face Inference Providers (backup)
"""
import os
import re
import time
import requests
from flask import Flask, request, jsonify, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=None)
PUBLIC = {"manifest.json", "icon-192.png", "icon-512.png"}

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
HF_URL = "https://router.huggingface.co/v1/chat/completions"

GEMINI_LIST_URL = "https://generativelanguage.googleapis.com/v1beta/openai/models"
_cache = {"t": 0, "models": []}


def gemini_models():
    """Ask Google which models exist right now (names change often), newest flash first."""
    if _cache["models"] and time.time() - _cache["t"] < 3600:
        return _cache["models"]
    found = []
    try:
        r = requests.get(GEMINI_LIST_URL, timeout=20, headers={"Authorization": f"Bearer {GEMINI_KEY}"})
        ids = [m.get("id", "").replace("models/", "") for m in r.json().get("data", [])]
        bad = ("image", "tts", "audio", "live", "embed", "robotics", "computer", "native", "learnlm")
        ids = [i for i in ids if i.startswith("gemini") and "flash" in i and not any(b in i for b in bad)]
        def key(i):
            n = re.search(r"\d+(?:\.\d+)?", i)
            return (-(float(n.group()) if n else 0), "lite" in i, "preview" in i, i)
        found = sorted(ids, key=key)[:3]
    except Exception:
        pass
    models = [m for m in [os.environ.get("GEMINI_MODEL"), "gemini-flash-latest"] + found if m]
    models = list(dict.fromkeys(models))
    _cache.update(t=time.time(), models=models)
    return models
HF_TEXT = ["openai/gpt-oss-120b", "meta-llama/Llama-3.3-70B-Instruct", "Qwen/Qwen2.5-72B-Instruct"]
HF_VISION = ["Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen2.5-VL-72B-Instruct"]


def providers(vision):
    out = []
    if GEMINI_KEY:
        out.append((GEMINI_URL, GEMINI_KEY, gemini_models()))
    if HF_TOKEN:
        out.append((HF_URL, HF_TOKEN, HF_VISION if vision else HF_TEXT))
    return out


def call(messages, vision=False):
    """Try every provider/model in order. Returns (text or None, log)."""
    log = []
    for url, key, models in providers(vision):
        for m in models:
            payload = {"model": m, "messages": messages, "max_tokens": 900, "temperature": 0.4}
            if m.startswith("gemini-2.5"):
                payload["reasoning_effort"] = "low"
            r = None
            for attempt in range(2):  # retry once if the model is busy (503)
                try:
                    r = requests.post(url, json=payload, timeout=90,
                                      headers={"Authorization": f"Bearer {key}"})
                except requests.RequestException as e:
                    log.append(f"{m}: network error {e}")
                    break
                if r.status_code != 503:
                    break
                time.sleep(2)
            if r is None:
                continue
            if r.status_code != 200:
                log.append(f"{m}: {r.status_code} {r.text[:100]}")
                if r.status_code in (401, 402, 429):
                    break  # key/credit/limit problem: skip this provider's other models
                continue
            try:
                text = (r.json()["choices"][0]["message"].get("content") or "").strip()
            except Exception:
                text = ""
            if text:
                return text, log
            log.append(f"{m}: empty answer")
    return None, log


@app.route("/")
def index():
    return send_from_directory(BASE, "index.html")


@app.route("/<name>")
def public_file(name):
    if name in PUBLIC:
        return send_from_directory(BASE, name)
    return "Not found", 404


@app.route("/api/test")
def test():
    """Open https://YOUR-LINK/api/test in a browser to see what is wrong."""
    out = {"gemini_key_set": bool(GEMINI_KEY), "hf_token_set": bool(HF_TOKEN),
           "gemini_models_tried": gemini_models() if GEMINI_KEY else []}
    if providers(False):
        text, log = call([{"role": "user", "content": "Say hello in Hindi in 5 words."}])
        out.update(answer=text, log=log)
    return jsonify(out)


@app.route("/api/ask", methods=["POST"])
def ask():
    if not providers(False):
        return jsonify(error="Server has no GEMINI_API_KEY or HF_TOKEN set."), 500
    data = request.get_json(force=True, silent=True) or {}
    inp, images = data.get("input"), data.get("images") or []
    messages = [{"role": "user", "content": inp}] if isinstance(inp, str) else list(inp or [])
    if not messages:
        return jsonify(error="Empty question."), 400
    messages = messages[-8:]
    if images:
        messages[-1] = {"role": "user", "content": [
            {"type": "text", "text": messages[-1]["content"]},
            {"type": "image_url", "image_url": {"url": images[0]}}]}
    text, log = call(messages, vision=bool(images))
    if text is None:
        return jsonify(error=" | ".join(log)[:400] or "No answer."), 502
    return jsonify(text=text)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
