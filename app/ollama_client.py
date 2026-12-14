"""Talk to a local Ollama server over HTTP for chat and model discovery."""

from typing import Any

import requests


class OllamaClient:
    """Thin HTTP client for local Ollama chat and tool calling."""

    def __init__(self, base_url: str, timeout_seconds: int) -> None:
        """Store the local Ollama server address and request timeout."""
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Send chat messages to Ollama and return the assistant message dict."""
        # Build the request body; stream=False returns one complete JSON reply.
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        data = self._post_json("/api/chat", payload)
        message = data.get("message")
        if not isinstance(message, dict):
            raise RuntimeError(f"Unexpected Ollama response format: {data}")
        return message

    def list_models(self) -> list[str]:
        """Return the names of all models currently downloaded in Ollama."""
        url = f"{self._base_url}/api/tags"
        try:
            response = requests.get(url, timeout=self._timeout_seconds)
            response.raise_for_status()
        except requests.RequestException as error:
            raise ConnectionError(
                f"Cannot reach Ollama at {self._base_url}. "
                f"Make sure Ollama is running. Details: {error}"
            ) from error

        models = response.json().get("models", [])
        return [item["name"] for item in models if "name" in item]

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one POST request to Ollama and turn network errors into clear tips."""
        url = f"{self._base_url}{path}"
        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self._timeout_seconds,
            )
        except requests.ConnectionError as error:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self._base_url}. "
                "Start Ollama first (for example: `ollama serve`)."
            ) from error
        except requests.Timeout as error:
            raise TimeoutError(
                f"Ollama timed out after {self._timeout_seconds}s. "
                "Try a smaller model or raise ollama.timeout_seconds in settings.yaml."
            ) from error

        # Show Ollama's own error text (for example if a model is not pulled yet).
        if not response.ok:
            raise RuntimeError(
                f"Ollama error ({response.status_code}): {response.text.strip()}"
            )
        return response.json()
