"""
Kisan Mitra - independent web app (Flask + Hugging Face Inference Providers)
Set the HF_TOKEN environment variable on the SERVER. Never put it in HTML.
"""
import os
import requests
from flask import Flask, request, jsonify, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=None)
PUBLIC = {"manifest.json", "icon-192.png", "icon-512.png"}

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
URL = "https://router.huggingface.co/v1/chat/completions"
# Models are tried in order until one works. Set TEXT_MODEL / VISION_MODEL to put your own first.
TEXT_MODELS = [m for m in [os.environ.get("TEXT_MODEL"), "openai/gpt-oss-120b",
               "meta-llama/Llama-3.3-70B-Instruct", "Qwen/Qwen2.5-72B-Instruct",
               "meta-llama/Llama-3.1-8B-Instruct"] if m]
VISION_MODELS = [m for m in [os.environ.get("VISION_MODEL"), "Qwen/Qwen2.5-VL-7B-Instruct",
                 "Qwen/Qwen2.5-VL-72B-Instruct", "meta-llama/Llama-3.2-11B-Vision-Instruct"] if m]


def call(models, messages):
    """Try each model; return (text, log). text is None if all fail."""
    log = []
    for m in models:
        try:
            r = requests.post(URL, timeout=90, headers={"Authorization": f"Bearer {HF_TOKEN}"},
                              json={"model": m, "messages": messages, "max_tokens": 900, "temperature": 0.4})
        except requests.RequestException as e:
            log.append(f"{m}: network error {e}")
            continue
        if r.status_code != 200:
            log.append(f"{m}: {r.status_code} {r.text[:120]}")
            if r.status_code == 401:
                break  # bad token: no point trying other models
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
    out = {"token_set": bool(HF_TOKEN), "token_starts_with_hf_": HF_TOKEN.startswith("hf_")}
    if HF_TOKEN:
        text, log = call(TEXT_MODELS, [{"role": "user", "content": "Say hello in Hindi in 5 words."}])
        out.update(text_answer=text, text_log=log)
    return jsonify(out)


@app.route("/api/ask", methods=["POST"])
def ask():
    if not HF_TOKEN:
        return jsonify(error="Server has no HF_TOKEN set."), 500
    data = request.get_json(force=True, silent=True) or {}
    inp, images = data.get("input"), data.get("images") or []
    messages = [{"role": "user", "content": inp}] if isinstance(inp, str) else list(inp or [])
    if not messages:
        return jsonify(error="Empty question."), 400
    messages = messages[-8:]
    if images:
        content = [{"type": "text", "text": messages[-1]["content"]},
                   {"type": "image_url", "image_url": {"url": images[0]}}]
        messages[-1] = {"role": "user", "content": content}
    text, log = call(VISION_MODELS if images else TEXT_MODELS, messages)
    if text is None:
        return jsonify(error=" | ".join(log)[:400] or "No answer."), 502
    return jsonify(text=text)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
