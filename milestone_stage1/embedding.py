from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from .config import EmbeddingConfig
from .utils import normalize_vector


class Embedder(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        raise NotImplementedError


class HashingEmbedder(Embedder):
    """Dependency-free feature hashing for tests and offline flow validation."""

    provider_name = "hash"

    def __init__(self, dimensions: int = 512):
        if dimensions < 8:
            raise ValueError("Hash embedding dimensions must be at least 8.")
        self.dimensions = dimensions
        self.model_name = f"sha256-feature-hash-{dimensions}"

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[\w./@#'-]+", text.lower(), flags=re.UNICODE)
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        return normalize_vector(vector)


class OpenAICompatibleEmbedder(Embedder):
    provider_name = "openai_compatible"

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        timeout_seconds: int = 120,
    ):
        if not api_key:
            raise ValueError("Embedding API key is empty.")
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def embed(self, text: str) -> list[float]:
        body = json.dumps({"model": self.model_name, "input": text}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout_seconds
            ) as response:
                payload: dict[str, Any] = json.loads(
                    response.read().decode("utf-8")
                )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Embedding endpoint returned HTTP {exc.code}: {detail}"
            ) from exc
        vector = payload["data"][0]["embedding"]
        return normalize_vector([float(item) for item in vector])


class SentenceTransformerEmbedder(Embedder):
    provider_name = "sentence_transformers"

    def __init__(self, model: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Install sentence-transformers to use this embedding provider."
            ) from exc
        self.model_name = model
        self._model = SentenceTransformer(model)

    def embed(self, text: str) -> list[float]:
        vector = self._model.encode(text, normalize_embeddings=True)
        return [float(item) for item in vector]


def build_embedder(config: EmbeddingConfig) -> Embedder:
    if config.provider == "hash":
        return HashingEmbedder(config.dimensions)
    if config.provider == "openai_compatible":
        return OpenAICompatibleEmbedder(
            model=config.model,
            base_url=os.getenv("OPENAI_BASE_URL", config.base_url),
            api_key=os.getenv(config.api_key_env, ""),
            timeout_seconds=config.timeout_seconds,
        )
    if config.provider == "sentence_transformers":
        return SentenceTransformerEmbedder(config.model)
    raise ValueError(f"Unknown embedding provider: {config.provider}")
