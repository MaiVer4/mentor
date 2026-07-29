"""LLMClient: Light client to send completions to OpenRouter or OpenAI."""

import logging
from typing import Dict, Any
from app.config.settings import Settings
from app.core.interfaces.llm_client import BaseLLMClient

logger = logging.getLogger(__name__)

class LLMClient(BaseLLMClient):
    def __init__(self, settings: Settings):
        self.settings = settings

    def ask(self, system_prompt: str, user_prompt: str, **kwargs) -> str | None:

        if not self.settings.openrouter_api_key:
            logger.warning("OPENROUTER_API_KEY is not set. LLM call skipped.")
            return None
        
        try:
            import httpx
        except ImportError:
            logger.warning("httpx is not installed. LLM call skipped.")
            return None

        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/google/antigravity",
            "Referer": "https://github.com/google/antigravity",
            "X-Title": "Mentor IA (Query Processor)",
        }
        payload = {
            "model": self.settings.openrouter_chat_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 3000,
        }

        try:
            with httpx.Client(timeout=15) as client:
                response = client.post(self.settings.openrouter_chat_url, headers=headers, json=payload)
                if response.status_code >= 400:
                    logger.error(
                        "LLM call returned error status %d: %s",
                        response.status_code,
                        response.text,
                    )
                    return None
                data = response.json()
                choices = data.get("choices", [])
                if choices:
                    return choices[0].get("message", {}).get("content")
        except Exception as exc:
            logger.error("LLM call failed: %s", exc)

        return None
