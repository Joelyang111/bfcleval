from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any


class ChatClient(ABC):
    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class OpenAICompatibleChatClient(ChatClient):
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        temperature: float,
        timeout_seconds: int,
        max_retries: int,
    ):
        if not api_key:
            raise ValueError("Chat API key is empty")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        # GPT-5-compatible endpoints commonly reject temperature.  The
        # extraction model therefore uses the endpoint default when selected.
        if not self.model.lower().startswith("gpt-5"):
            payload["temperature"] = self.temperature
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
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
                return str(payload["choices"][0]["message"]["content"])
            except (urllib.error.URLError, urllib.error.HTTPError, KeyError) as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2**attempt)
        raise RuntimeError(f"Chat completion failed: {last_error}")


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1]).strip()
        if stripped.startswith("json"):
            stripped = stripped[4:].lstrip()
    decoder = json.JSONDecoder()
    candidates = [stripped]
    start = stripped.find("{")
    if start >= 0 and start:
        candidates.append(stripped[start:])
    last_error: json.JSONDecodeError | None = None
    value: Any = None
    for candidate in candidates:
        try:
            value = decoder.decode(candidate)
            break
        except json.JSONDecodeError as exc:
            last_error = exc
            repaired = _repair_invalid_json_escapes(candidate)
            if repaired != candidate:
                try:
                    value = decoder.decode(repaired)
                    break
                except json.JSONDecodeError as repaired_error:
                    last_error = repaired_error
    if value is None:
        assert last_error is not None
        raise last_error
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object from the language model")
    return value


def _repair_invalid_json_escapes(text: str) -> str:
    """Escape backslashes that an LLM emitted inside JSON strings incorrectly.

    Tool names, paths, and regular expressions often contain sequences such as
    ``\\_`` or ``\\(``, which are not legal JSON escapes.  Valid JSON escapes
    are preserved byte-for-byte; only invalid ones receive an extra slash.
    """
    valid_simple = set('"\\/bfnrt')
    output: list[str] = []
    in_string = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == '"' and (index == 0 or text[index - 1] != "\\"):
            in_string = not in_string
            output.append(char)
            index += 1
            continue
        if in_string and char == "\\":
            if index + 1 >= len(text):
                output.append("\\\\")
                index += 1
                continue
            following = text[index + 1]
            if following in valid_simple:
                output.extend((char, following))
                index += 2
                continue
            if following == "u" and index + 5 < len(text):
                digits = text[index + 2 : index + 6]
                if all(digit in "0123456789abcdefABCDEF" for digit in digits):
                    output.append(text[index : index + 6])
                    index += 6
                    continue
            output.extend(("\\\\", following))
            index += 2
            continue
        output.append(char)
        index += 1
    return "".join(output)
