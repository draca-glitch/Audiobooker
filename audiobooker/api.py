"""LLM client for the chapter parser.

Supports two API shapes:

  - "anthropic"  → POST {base_url}/messages (Anthropic native API)
  - "openai"     → POST {base_url}/chat/completions (OpenAI / DigitalOcean
                   Gradient / vLLM / LM Studio / OpenRouter / Ollama)

Both shapes return a flat string from `parse_chapter_call`.
"""

from __future__ import annotations

import httpx

from audiobooker.retry import with_retry


class TruncatedOutputError(RuntimeError):
    """The model hit its output token budget mid-response.

    Raised instead of returning a silently incomplete answer. The chapter
    parser catches this (like any parse failure) and falls back to
    splitting the chapter in half, which is the designed remedy for
    output-budget overflow. Without this signal, JSON recovery would
    salvage the truncated array and the tail of the chapter would vanish
    from the audiobook without an error.
    """


class RefusalError(RuntimeError):
    """The model declined the request (Anthropic stop_reason "refusal").

    The text was not parsed. The caller retries on another model and, when
    that also fails, fails the chapter; it never drops the passage.
    """


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        compat: str = "anthropic",
        max_tokens: int = 16384,
        effort: str | None = None,
    ):
        self.effort = effort
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.compat = compat
        self.max_tokens = max_tokens

    def with_model(self, model: str) -> "LLMClient":
        """The same endpoint and key on another model (shares the usage counter)."""
        other = LLMClient(self.base_url, model, self.api_key, self.compat,
                          self.max_tokens, self.effort)
        other.usage = self.usage
        return other

    def _count(self, usage: dict | None, in_key: str, out_key: str) -> None:
        usage = usage or {}
        self.usage["calls"] += 1
        self.usage["input_tokens"] += int(usage.get(in_key) or 0)
        self.usage["output_tokens"] += int(usage.get(out_key) or 0)

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Send a single-turn system+user prompt and return the assistant text."""
        if self.compat == "anthropic":
            return self._chat_anthropic(system_prompt, user_prompt)
        if self.compat == "openai":
            return self._chat_openai(system_prompt, user_prompt)
        raise ValueError(f"unknown compat mode {self.compat!r}")

    def _chat_anthropic(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/messages"
        body: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if self.effort:
            body["output_config"] = {"effort": self.effort}

        def _call():
            resp = httpx.post(
                url,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=body,
                timeout=httpx.Timeout(connect=30.0, read=600.0, write=30.0, pool=30.0),
            )
            resp.raise_for_status()
            return resp.json()

        data = with_retry(_call, what="anthropic parser")
        self._count(data.get("usage"), "input_tokens", "output_tokens")
        if data.get("stop_reason") == "refusal":
            details = data.get("stop_details") or {}
            raise RefusalError(
                f"{self.model} declined the passage "
                f"(category: {details.get('category') or 'not given'})"
            )
        if data.get("stop_reason") == "max_tokens":
            raise TruncatedOutputError(
                f"anthropic response truncated at max_tokens={self.max_tokens}"
            )
        # Anthropic returns content as a list of blocks
        blocks = data.get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

    def _chat_openai(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"

        def _call():
            resp = httpx.post(
                url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": self.max_tokens,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=httpx.Timeout(connect=30.0, read=300.0, write=30.0, pool=30.0),
            )
            resp.raise_for_status()
            return resp.json()

        data = with_retry(_call, what="openai parser")
        self._count(data.get("usage"), "prompt_tokens", "completion_tokens")
        choice = data["choices"][0]
        if choice.get("finish_reason") == "content_filter":
            raise RefusalError(f"{self.model} declined the passage (content filter)")
        if choice.get("finish_reason") == "length":
            raise TruncatedOutputError(
                f"openai-compat response truncated at max_tokens={self.max_tokens}"
            )
        return choice["message"]["content"] or ""
