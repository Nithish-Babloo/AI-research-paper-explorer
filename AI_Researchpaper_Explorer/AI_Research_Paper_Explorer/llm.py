"""Groq text generation and local FastEmbed embeddings."""
import hashlib
import json
import os
import re
import time

import numpy as np
from groq import APIConnectionError, APIStatusError, Groq, InternalServerError, RateLimitError

import config

CACHE_DIR = ".cache"
os.makedirs(CACHE_DIR, exist_ok=True)

_client = None
_embedder = None


def client():
    global _client
    if _client is None:
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
        _client = Groq(api_key=config.GROQ_API_KEY, timeout=90.0, max_retries=0)
    return _client


def _get_embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding(model_name=config.EMBED_MODEL)
    return _embedder


def embed(texts: list[str], query: bool = False) -> np.ndarray:
    """Return normalized BGE vectors; BGE recommends query:/passage: prefixes."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    prefix = "query: " if query else "passage: "
    prepared = [prefix + str(text).strip() for text in texts]
    vectors = list(_get_embedder().embed(prepared))
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-9, None)


def generate(prompt: str, json_mode: bool = False) -> str:
    """Generate with prompt caching, retries, and optional fallback model."""
    cache_key = hashlib.sha256((str(json_mode) + prompt).encode("utf-8")).hexdigest()
    cache_path = os.path.join(CACHE_DIR, cache_key + ".txt")
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as cache_file:
            return cache_file.read()

    models = [config.GEN_MODEL]
    if config.FALLBACK_MODEL and config.FALLBACK_MODEL not in models:
        models.append(config.FALLBACK_MODEL)

    last_error = None
    for model in models:
        for attempt in range(3):
            try:
                kwargs = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                response = client().chat.completions.create(**kwargs)
                result = response.choices[0].message.content or ""
                if not result.strip():
                    raise RuntimeError(f"Groq returned an empty response from model {model}.")
                with open(cache_path, "w", encoding="utf-8") as cache_file:
                    cache_file.write(result)
                return result

            except RateLimitError as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(20 * (attempt + 1))
            except (InternalServerError, APIConnectionError) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(5 * (attempt + 1))
            except APIStatusError as exc:
                last_error = exc
                # Model/request compatibility errors may work with the fallback.
                if exc.status_code in (400, 404, 413, 422):
                    break
                raise

    raise RuntimeError(
        "Groq generation failed. Check the model ID, API key, request size, and rate limits. "
        f"Last error: {last_error}"
    ) from last_error


def generate_json(prompt: str) -> dict:
    raw = generate(prompt, json_mode=True).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise ValueError("The model did not return valid JSON. Try rerunning this analysis.")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("The model's JSON response must be an object.")
    return value
