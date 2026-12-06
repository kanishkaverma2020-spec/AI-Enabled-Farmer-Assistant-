"""
Kisan Mitra - independent web app (Flask + Hugging Face Inference Providers)
Run:  set HF_TOKEN=hf_xxx   (Windows)   |   export HF_TOKEN=hf_xxx   (Mac/Linux)
      python app.py   ->  open http://127.0.0.1:5000
The token stays on the SERVER only. Never put it in the HTML/JavaScript.
"""
import os
import requests
from flask import Flask, request, jsonify, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=None)
PUBLIC = {"manifest.json", "icon-192.png", "icon-512.png"}

HF_TOKEN = os.environ.get("HF_TOKEN", "")
URL = "https://router.huggingface.co/v1/chat/completions"
# Change these two lines if a model is unavailable or answers badly in your language.
TEXT_MODEL = os.environ.get("TEXT_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.environ.get("VISION_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")


@app.route("/")
def index():
    return send_from_directory(BASE, "index.html")


@app.route("/<name>")
def public_file(name):
    if name in PUBLIC:
        return send_from_directory(BASE, name)
    return "Not found", 404


@app.route("/api/ask", methods=["POST"])
def ask():
    if not HF_TOKEN:
        return jsonify(error="Server has no HF_TOKEN set."), 500
    data = request.get_json(force=True, silent=True) or {}
    inp, images = data.get("input"), data.get("images") or []

    # accept a plain string or a list of {role, content} messages
    messages = [{"role": "user", "content": inp}] if isinstance(inp, str) else list(inp or [])
    if not messages:
        return jsonify(error="Empty question."), 400
    messages = messages[-8:]

    if images:  # attach photo(s) to the last user message
        last = messages[-1]
        content = [{"type": "text", "text": last["content"]}]
        for img in images[:1]:
            content.append({"type": "image_url", "image_url": {"url": img}})
        messages[-1] = {"role": "user", "content": content}

    payload = {"model": VISION_MODEL if images else TEXT_MODEL,
               "messages": messages, "max_tokens": 700, "temperature": 0.4}
    try:
        r = requests.post(URL, json=payload, timeout=90,
                          headers={"Authorization": f"Bearer {HF_TOKEN}"})
    except requests.RequestException as e:
        return jsonify(error=f"Network error: {e}"), 502
    if r.status_code != 200:
        return jsonify(error=f"AI service error {r.status_code}: {r.text[:200]}"), 502
    text = r.json()["choices"][0]["message"].get("content") or ""
    return jsonify(text=text.strip())


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
