"""OpenRouter catalog parsing and bounded free chat-model preflight.

The catalog is only a candidate list. A model is considered usable by the UI
only after it passes a small chat-completion probe.
"""

from decimal import Decimal, InvalidOperation
from typing import Any

import requests

MODELS_URL = "https://openrouter.ai/api/v1/models"
CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_PROBE_MAX_TOKENS = 32
MODEL_PROBE_MAX_ATTEMPTS = 3
# OpenRouter's own free router. It answers a full drafting prompt without
# burning the output budget on reasoning, unlike most single free models.
PREFERRED_FREE_CHAT_MODEL = "openrouter/free"
# CLI-only fallback. The Streamlit app does not trust this static value: it
# refreshes the OpenRouter catalog and verifies a free candidate at startup.
LAST_KNOWN_GOOD_FREE_MODEL = PREFERRED_FREE_CHAT_MODEL


def _is_zero_price(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return Decimal(str(value).strip()) == 0
    except (InvalidOperation, ValueError):
        return False


def _supports_text_chat(model: dict) -> bool:
    architecture = model.get("architecture") or {}
    inputs = architecture.get("input_modalities")
    outputs = architecture.get("output_modalities")
    if isinstance(inputs, list) and isinstance(outputs, list):
        return "text" in inputs and "text" in outputs

    # Support the compact OpenRouter modality form, e.g. text+image->text.
    modality = str(architecture.get("modality") or "")
    if "->" not in modality:
        return False
    input_mode, output_mode = modality.lower().split("->", 1)
    return "text" in input_mode and "text" in output_mode


def _is_free_chat_candidate(model: dict) -> bool:
    pricing = model.get("pricing") or {}
    return (
        model.get("free") is True
        and isinstance(pricing, dict)
        and _is_zero_price(pricing.get("prompt"))
        and _is_zero_price(pricing.get("completion"))
        and _supports_text_chat(model)
    )


def parse_free_chat_models(payload: Any) -> list[dict]:
    """Return only explicitly zero-priced models that accept and emit text."""
    if not isinstance(payload, dict):
        return []
    raw_models = payload.get("data") or payload.get("models") or []
    if not isinstance(raw_models, list):
        return []

    parsed = []
    seen = set()
    for model in raw_models:
        if not isinstance(model, dict):
            continue
        model_id = str(model.get("id") or "").strip()
        pricing = model.get("pricing") or {}
        if not model_id or model_id in seen or not isinstance(pricing, dict):
            continue
        if not (_is_zero_price(pricing.get("prompt")) and _is_zero_price(pricing.get("completion"))):
            continue
        if not _supports_text_chat(model):
            continue

        context_length = model.get("context_length")
        top_provider = model.get("top_provider") or {}
        if not context_length and isinstance(top_provider, dict):
            context_length = top_provider.get("context_length")
        parsed.append({
            "id": model_id,
            "free": True,
            "context": context_length,
            "pricing": pricing,
            "architecture": model.get("architecture") or {},
        })
        seen.add(model_id)
    return parsed


def fetch_free_chat_models(api_key: str | None) -> list[dict]:
    """Fetch the current catalog. Never substitute a hard-coded stale list."""
    if not api_key:
        return []
    try:
        response = requests.get(
            MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
        )
        response.raise_for_status()
        return parse_free_chat_models(response.json())
    except Exception:
        return []


def probe_free_chat_model(model: dict, api_key: str | None) -> bool:
    """Test a catalog-confirmed free text model with a tiny completion."""
    if not api_key or not isinstance(model, dict):
        return False
    if not _is_free_chat_candidate(model):
        return False

    try:
        response = requests.post(
            CHAT_COMPLETIONS_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model["id"],
                "messages": [{"role": "user", "content": "Reply exactly OK."}],
                "max_tokens": MODEL_PROBE_MAX_TOKENS,
                "temperature": 0,
                "stream": False,
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices") or []
        if not choices:
            return False
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return bool(content.strip())
        if isinstance(content, list):
            return any(str(part.get("text") or "").strip() for part in content if isinstance(part, dict))
        return False
    except Exception:
        return False


def verify_free_chat_models(
    candidates: list[dict],
    api_key: str | None,
    *,
    max_attempts: int = MODEL_PROBE_MAX_ATTEMPTS,
    max_verified: int = 3,
    probe=probe_free_chat_model,
) -> list[dict]:
    """Preflight at most max_attempts free text candidates; return only passes."""
    if not api_key:
        return []
    verified = []
    attempts = 0
    for model in candidates or []:
        if attempts >= max_attempts or len(verified) >= max_verified:
            break
        if not isinstance(model, dict) or not _is_free_chat_candidate(model):
            continue
        attempts += 1
        if probe(model, api_key):
            verified.append(model)
    return verified


def choose_default_model(models: list[dict], preferred: str | None = None) -> str | None:
    """Prefer the user's verified choice, then OpenRouter's free router."""
    model_ids = [model.get("id") for model in models or [] if model.get("id")]
    if preferred in model_ids:
        return preferred
    if PREFERRED_FREE_CHAT_MODEL in model_ids:
        return PREFERRED_FREE_CHAT_MODEL
    return model_ids[0] if model_ids else None
