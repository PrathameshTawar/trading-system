"""
xai_adapter.py
==============
Backward-compatible shim — delegates to LLMAdapter with provider="xai".

Existing code that imports XAIAdapter continues to work unchanged.
New code should import LLMAdapter directly for provider-agnostic usage.
"""

from __future__ import annotations
from integrations.llm_adapter import LLMAdapter


class XAIAdapter(LLMAdapter):
    """LLMAdapter locked to the xAI Grok provider."""

    DEFAULT_MODEL = "grok-3-mini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> None:
        import os
        super().__init__(
            provider="xai",
            api_key=api_key or os.environ.get("XAI_API_KEY", ""),
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
