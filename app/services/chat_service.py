import logging
import httpx
from app.config.settings import Settings

logger = logging.getLogger("chat_service")


class ChatService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()

    def ask(self, prompt: str, system_prompt: str | None = None) -> str | None:
        """Sends a prompt to OpenRouter chat completions API."""
        if not self.settings.openrouter_api_key:
            logger.warning("OpenRouter API Key not set.")
            return None

        system_prompt = system_prompt or "Eres un asistente técnico especializado en ingeniería de software."
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/google/antigravity",
            "Referer": "https://github.com/google/antigravity",
            "X-Title": "Mentor IA",
        }
        payload = {
            "model": self.settings.openrouter_chat_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 1000,
        }

        # Safe headers helper for logging
        safe_headers = dict(headers)
        if "Authorization" in safe_headers:
            auth_val = safe_headers["Authorization"]
            if auth_val.startswith("Bearer "):
                key = auth_val[7:]
                if len(key) > 8:
                    safe_headers["Authorization"] = f"Bearer {key[:4]}...{key[-4:]}"
                else:
                    safe_headers["Authorization"] = "Bearer [REDACTED]"
            else:
                safe_headers["Authorization"] = "[REDACTED]"

        try:
            with httpx.Client(timeout=30) as client:
                response = client.post(self.settings.openrouter_chat_url, headers=headers, json=payload)
        except Exception as exc:
            logger.error(
                f"OpenRouter Chat connection failure.\n"
                f"Endpoint: {self.settings.openrouter_chat_url}\n"
                f"Model: {self.settings.openrouter_chat_model}\n"
                f"Headers: {safe_headers}\n"
                f"Payload: {payload}\n"
                f"Error: {exc}"
            )
            return None

        status_code = response.status_code
        content_type = response.headers.get("content-type", "") or ""
        body_snippet = response.text[:500] if response.text else ""

        def log_failure(err_msg: str):
            logger.error(
                f"OpenRouter Chat error: {err_msg}\n"
                f"Endpoint: {self.settings.openrouter_chat_url}\n"
                f"Model: {self.settings.openrouter_chat_model}\n"
                f"Headers: {safe_headers}\n"
                f"Payload: {payload}\n"
                f"Status Code: {status_code}\n"
                f"Content-Type: {content_type}\n"
                f"Response Body: {body_snippet}"
            )

        if "text/html" in content_type or body_snippet.strip().startswith("<!DOCTYPE html>"):
            log_failure("HTML response received instead of JSON in chat completions.")
            return None

        if status_code >= 400:
            log_failure("HTTP Error Status returned from OpenRouter Chat.")
            return None

        try:
            data = response.json()
        except ValueError as exc:
            log_failure(f"Invalid JSON decoding in chat completions: {exc}")
            return None

        choices = data.get("choices", [])
        if not choices:
            log_failure("No choices returned from OpenRouter Chat response.")
            return None

        message = choices[0].get("message", {}).get("content")
        return message
