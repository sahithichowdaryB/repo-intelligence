"""Shared OpenRouter chat completions client."""

from __future__ import annotations

import httpx

from backend.core.config import settings


def call_openrouter_chat(
    *,
    user_prompt: str,
    api_key: str,
    model: str,
    base_url: str | None = None,
    app_name: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0,
    timeout: int | None = None,
    client: httpx.Client | None = None,
) -> str:
    """Send a single user message to OpenRouter and return assistant text."""
    resolved_base_url = (base_url or settings.openrouter_base_url).rstrip("/")
    resolved_app_name = app_name or settings.openrouter_app_name
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/repo-intelligence",
        "X-Title": resolved_app_name,
    }
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    url = f"{resolved_base_url}/chat/completions"

    if client is not None:
        response = client.post(url, headers=headers, json=body)
    else:
        with httpx.Client(timeout=timeout or settings.llm_timeout) as ephemeral:
            response = ephemeral.post(url, headers=headers, json=body)

    if response.status_code >= 400:
        response.raise_for_status()
    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("OpenRouter response missing choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not content or not str(content).strip():
        raise ValueError("OpenRouter response missing message content")
    return str(content).strip()
