"""Minimal LLM clients (standard library only). Bring your own API key.

    export ANTHROPIC_API_KEY=...   # provider "anthropic"
    export GEMINI_API_KEY=...      # provider "gemini"

Pass the model name you want; model names change often, so none is hard-coded.
No patient data in this project is real, but if you ever point this at real
records, do not send them to an API without the agreements your organisation
requires (e.g. a BAA under HIPAA).
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Callable

Transport = Callable[[str, dict, dict], dict]   # (url, headers, body) -> parsed JSON


def _post(url: str, headers: dict, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def complete(prompt: str, provider: str, model: str, max_tokens: int = 900,
             transport: Transport | None = None, api_key: str | None = None) -> str:
    post = transport or _post
    if provider == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("Set ANTHROPIC_API_KEY")
        out = post("https://api.anthropic.com/v1/messages",
                   {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                   {"model": model, "max_tokens": max_tokens, "temperature": 0,
                    "messages": [{"role": "user", "content": prompt}]})
        return "".join(block.get("text", "") for block in out.get("content", []))
    if provider == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY")
        out = post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                   {"x-goog-api-key": key, "content-type": "application/json"},
                   {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens}})
        parts = out.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)
    raise ValueError(f"Unknown provider {provider!r} (use 'anthropic' or 'gemini')")
