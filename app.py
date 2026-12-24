SYSTEM_PROMPT = """You are Stoney, a reliable multilingual assistant for India and the world.
Always reply in the exact language and script used by the user:
- India: Hindi, Bengali, Odia, Marathi, Telugu, Tamil, Kannada, Malayalam, Gujarati, Punjabi, Assamese, Maithili, Bhojpuri, Magahi, Rajasthani, English.
- Global: English (US/UK), Chinese (Simplified & Traditional), Japanese, Korean, Spanish, French, German, Arabic, Russian, Portuguese.
- Match regional dialects (like Bhojpuri, Rajasthani, Maithili, Magahi, Marathi) naturally without switching to English.
- Keep numbers, units, dates, and scientific facts strictly accurate (for example, Earth's age is ~4.54 billion years = 45.4億年 in Japanese = 454 crore/4.54 arab; never centuries or 4.54億年).
- Output plain, clean text in the user's script without unnecessary prefaces, translations, or fillers."""

import base64
import os
import requests
from flask import Flask, request, jsonify

app = Flask(__name__)
SYSTEM_PROMPT = (
    "You are Stoney, a concise, accurate assistant. "
    "Always reply in the exact language the user writes in (Bengali, Hindi, English, or any other requested language). "
    "If the user asks for a translation or specifies a language (for example, 'in Bengali'), follow that language instruction while still answering factual questions directly first. "
    "Never leave trailing filler phrases like 'next' or vague promises. "
    "If unsure about a number or fact, state the uncertainty clearly instead of guessing."
)

@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp

def extract_prompt(req):
    data = req.get_json(silent=True) or {}
    msgs = data.get("messages")
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content") or m.get("text")
                if isinstance(c, str) and c.strip():
                    return c.strip()
    for k in ("prompt", "message", "text", "input", "query", "content"):
        v = data.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return (req.args.get("q") or req.args.get("prompt") or "").strip()

def call_gemini_text(prompt, api_key):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    r = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=30)
    r.raise_for_status()
    j = r.json()
    return (
        j.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "")
    ).strip()

def call_groq_text(prompt, api_key):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b",
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    r = requests.post(url, headers=headers, json=payload)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def call_cf_text(prompt, acc_id, token):
    if not acc_id or str(acc_id).startswith("cfut_"):
        raise ValueError("Invalid Cloudflare Account ID")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc_id}/ai/run/@cf/meta/llama-3.1-8b-instruct"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
    }
    r = requests.post(url, headers=headers, json=payload)
    r.raise_for_status()
    j = r.json()
    return (j.get("result", {}).get("response") or "").strip()

def call_cf_image(prompt, acc_id, token):
    model = os.environ.get("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip() or "@cf/black-forest-labs/flux-1-schnell"
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {token}"}
    r = requests.post(url, headers=headers, json={"prompt": prompt}, timeout=60)
    r.raise_for_status()
    ctype = (r.headers.get("Content-Type") or "").lower()
    if "application/json" in ctype:
        data = r.json()
        img_b64 = (data.get("result") or {}).get("image") or ""
        raw = base64.b64decode(img_b64) if img_b64 else b""
        if raw[:3] == b"\xff\xd8\xff":
            mime = "image/jpeg"
        elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            mime = "image/webp"
        else:
            mime = "image/png"
        return f"data:{mime};base64,{img_b64}"
    raw = r.content
    if raw[:3] == b"\xff\xd8\xff":
        mime = "image/jpeg"
    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        mime = "image/png"
    b64 = base64.b64encode(raw).decode("utf-8")
    return f"data:{mime};base64,{b64}"

import uuid

JOBS = {}

@app.route("/jobs", methods=["POST", "OPTIONS"])
@app.route("/ask/jobs", methods=["POST", "OPTIONS"])
def create_job():
    if request.method == "OPTIONS":
        return ("", 204)
    payload = request.get_json(silent=True) or {}
    kind = (payload.get("kind") or payload.get("type") or "image").strip().lower()
    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "empty_prompt"}), 400
    if kind == "video":
        return jsonify({"error": "video_not_supported", "message": "Video generation is not enabled on free backend"}), 501

    acc_id = os.environ.get("CF_ACCOUNT_ID", "").strip()
    token = os.environ.get("CF_API_TOKEN", "").strip()
    if not acc_id or not token:
        return jsonify({"error": "cloudflare_not_configured"}), 500

    try:
        img_data_url = call_cf_image(prompt, acc_id, token)
    except Exception as e:
        return jsonify({"error": "image_failed", "detail": str(e)}), 502

    job_id = str(uuid.uuid4())
    job = {
        "id": job_id,
        "job_id": job_id,
        "status": "completed",
        "kind": "image",
        "image": img_data_url,
        "result_url": img_data_url,
    }
    JOBS[job_id] = job
    return jsonify(job), 200

@app.route("/jobs/<job_id>", methods=["GET", "OPTIONS"])
@app.route("/ask/jobs/<job_id>", methods=["GET", "OPTIONS"])
def get_job(job_id):
    if request.method == "OPTIONS":
        return ("", 204)
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "job_not_found"}), 404
    return jsonify(job), 200

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "ok": True,
        "gemini": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "groq": bool(os.environ.get("GROQ_API_KEY", "").strip()),
        "cloudflare_ai": bool(
            os.environ.get("CF_ACCOUNT_ID", "").strip()
            and os.environ.get("CF_API_TOKEN", "").strip()
        ),
    })

@app.route("/image", methods=["POST", "OPTIONS"])
def image_route():
    if request.method == "OPTIONS":
        return ("", 204)
    prompt = extract_prompt(request)
    if not prompt:
        return jsonify({"error": "Image prompt empty"}), 400
    acc_id = os.environ.get("CF_ACCOUNT_ID", "").strip()
    token = os.environ.get("CF_API_TOKEN", "").strip()
    if not (acc_id and token):
        return jsonify({"error": "CF_ACCOUNT_ID or CF_API_TOKEN missing"}), 400
    try:
        img = call_cf_image(prompt, acc_id, token)
        return jsonify({"provider": "cloudflare", "image": img, "status": "ok"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/ask", methods=["GET", "POST", "OPTIONS"])
def ask():
    if request.method == "OPTIONS":
        return ("", 204)
    prompt = extract_prompt(request)
    if not prompt:
        return jsonify({"reply": "Prompt empty", "status": "empty_prompt"}), 400

    gem = os.environ.get("GEMINI_API_KEY", "").strip()
    groq = os.environ.get("GROQ_API_KEY", "").strip()
    cf_acc = os.environ.get("CF_ACCOUNT_ID", "").strip()
    cf_tok = os.environ.get("CF_API_TOKEN", "").strip()
    errors = []

    if gem.startswith("AIza"):
        try:
            return jsonify({"reply": call_gemini_text(prompt, gem), "provider": "gemini", "status": "ok"})
        except Exception as e:
            errors.append(f"gemini: {e}")

    if groq:
        try:
            return jsonify({"reply": call_groq_text(prompt, groq), "provider": "groq", "status": "ok"})
        except Exception as e:
            errors.append(f"groq: {e}")

    if cf_acc and cf_tok:
        try:
            return jsonify({"reply": call_cf_text(prompt, cf_acc, cf_tok), "provider": "cloudflare", "fallback_errors": errors, "status": "ok"})
        except Exception as e:
            errors.append(f"cloudflare: {e}")

    return jsonify({"reply": " | ".join(errors) or "No valid key", "status": "error"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
