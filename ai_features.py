"""K-E-N AI Lab helpers. Groq-only remote AI; local image/audio utilities are optional."""
import base64
import io
import math
import re
from collections import Counter

import requests
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

GROQ_BASE = "https://api.groq.com/openai/v1"
VISION_MODEL = "qwen/qwen3.8-27b"
STT_MODEL = "whisper-large-v3-turbo"


def groq_headers(api_key):
    return {"Authorization": f"Bearer {api_key}"}


def groq_transcribe(api_key, audio_bytes, filename="audio.wav", language=None):
    files = {"file": (filename, audio_bytes)}
    data = {"model": STT_MODEL, "response_format": "json"}
    if language and language != "Auto detect":
        data["language"] = language
    response = requests.post(
        f"{GROQ_BASE}/audio/transcriptions", headers=groq_headers(api_key),
        files=files, data=data, timeout=120,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Speech recognition error {response.status_code}: {response.text[:700]}")
    return response.json().get("text", "").strip()


def groq_tts(api_key, text, language="English"):
    if language == "Arabic (Saudi)":
        model, voice = "canopylabs/orpheus-arabic-saudi", "hana"
    else:
        model, voice = "canopylabs/orpheus-v1-english", "troy"
    response = requests.post(
        f"{GROQ_BASE}/audio/speech", headers={**groq_headers(api_key), "Content-Type": "application/json"},
        json={"model": model, "voice": voice, "input": text[:4000], "response_format": "wav"},
        timeout=120,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Text-to-speech error {response.status_code}: {response.text[:700]}")
    return response.content


def groq_text(api_key, model, prompt, system="You are a helpful assistant.", temperature=0.4):
    response = requests.post(
        f"{GROQ_BASE}/chat/completions", headers={**groq_headers(api_key), "Content-Type": "application/json"},
        json={"model": model, "temperature": temperature, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": prompt}
        ]}, timeout=100,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Groq error {response.status_code}: {response.text[:700]}")
    return response.json()["choices"][0]["message"]["content"].strip()


def groq_vision(api_key, image_bytes, question, mime="image/png"):
    encoded = base64.b64encode(image_bytes).decode("ascii")
    response = requests.post(
        f"{GROQ_BASE}/chat/completions", headers={**groq_headers(api_key), "Content-Type": "application/json"},
        json={"model": VISION_MODEL, "messages": [{"role": "user", "content": [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
        ]}]}, timeout=120,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Vision error {response.status_code}: {response.text[:700]}")
    return response.json()["choices"][0]["message"]["content"].strip()


def simple_vector_search(query, documents, top_k=5):
    """Small dependency-free TF-IDF cosine search for personal notes/memory."""
    def tokens(text):
        return re.findall(r"[a-z0-9]+", text.lower())
    docs = [str(x) for x in documents if str(x).strip()]
    if not docs:
        return []
    q = Counter(tokens(query))
    tokenized = [Counter(tokens(d)) for d in docs]
    df = Counter(t for doc in tokenized for t in doc)
    n = len(docs)
    def vec(counts):
        return {t: c * (math.log((n + 1) / (df[t] + 1)) + 1) for t, c in counts.items()}
    qv = vec(q)
    qnorm = math.sqrt(sum(v*v for v in qv.values())) or 1
    results = []
    for doc, counts in zip(docs, tokenized):
        dv = vec(counts)
        dnorm = math.sqrt(sum(v*v for v in dv.values())) or 1
        score = sum(v * dv.get(t, 0) for t, v in qv.items()) / (qnorm * dnorm)
        if score > 0:
            results.append((score, doc))
    return [doc for _, doc in sorted(results, reverse=True)[:top_k]]


def enhance_image(image, brightness=1.12, contrast=1.15, sharpness=1.35, denoise=False):
    img = ImageOps.exif_transpose(image).convert("RGB")
    if denoise:
        img = img.filter(ImageFilter.MedianFilter(size=3))
    img = ImageEnhance.Brightness(img).enhance(brightness)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = ImageEnhance.Sharpness(img).enhance(sharpness)
    return img


def transform_image(image, operation):
    img = ImageOps.exif_transpose(image).convert("RGB")
    if operation == "Black & white":
        return ImageOps.grayscale(img).convert("RGB")
    if operation == "Sepia":
        gray = ImageOps.grayscale(img)
        return ImageOps.colorize(gray, "#24152f", "#f2d2a0").convert("RGB")
    if operation == "Blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2))
    if operation == "Sharpen":
        return img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    if operation == "Flip horizontal":
        return ImageOps.mirror(img)
    if operation == "Rotate 90°":
        return img.rotate(90, expand=True)
    return img
