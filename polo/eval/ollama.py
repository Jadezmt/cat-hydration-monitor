"""Read-only questions to the Ollama server: is it up, which models does it
have, what is loaded and how much GPU memory does it take.

The harness never loads, unloads or changes a model through this client.
Models are loaded by the judge's own requests, so they are loaded with the
options (context length above all) that production would use; that is what
makes the memory figure from /api/ps the right one to report.
"""

from __future__ import annotations

import httpx


def canonical(model: str) -> str:
    """Ollama lists a model without a tag as ':latest'."""
    return model if ":" in model else f"{model}:latest"


class Ollama:
    def __init__(self, url: str, timeout_s: float = 10.0):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s

    def _get(self, path: str) -> dict | None:
        try:
            reply = httpx.get(f"{self.url}{path}", timeout=self.timeout_s)
            reply.raise_for_status()
            return reply.json()
        except (httpx.HTTPError, ValueError):
            return None

    def version(self) -> str | None:
        """The server's version, or None when it cannot be reached."""
        data = self._get("/api/version")
        return data.get("version") if data else None

    def models(self) -> dict[str, dict] | None:
        """Installed models by name: digest, file size, parameter size, quantisation."""
        data = self._get("/api/tags")
        if data is None:
            return None
        return {m["name"]: {"digest": m.get("digest"),
                            "file_bytes": m.get("size"),
                            "parameter_size": m.get("details", {}).get("parameter_size"),
                            "quantization": m.get("details", {}).get("quantization_level")}
                for m in data.get("models", [])}

    def loaded(self) -> dict[str, dict] | None:
        """Models in memory right now, by name. `vram_bytes` is what Ollama
        reports as on the GPU (size_vram); `bytes` is the whole loaded size, so
        vram_bytes < bytes means part of the model runs on the CPU."""
        data = self._get("/api/ps")
        if data is None:
            return None
        return {m["name"]: {"bytes": m.get("size"),
                            "vram_bytes": m.get("size_vram"),
                            "context_length": m.get("context_length")}
                for m in data.get("models", [])}
