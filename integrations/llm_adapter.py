"""
llm_adapter.py
==============
Provider-agnostic LLM adapter for SignalForge.

Checks environment variables in this priority order and uses the first
key it finds:

  1. XAI_API_KEY       → xAI Grok   (grok-3-mini)
  2. GEMINI_API_KEY    → Google Gemini  (gemini-2.0-flash)
  3. ANTHROPIC_API_KEY → Anthropic Claude  (claude-3-5-haiku-20241022)
  4. OPENAI_API_KEY    → OpenAI ChatGPT   (gpt-4o-mini)

You can also force a specific provider:
  LLM_PROVIDER = "xai" | "gemini" | "claude" | "openai"

All providers expose the same `.chat(prompt, system)` interface, so no
other code needs to change when you switch keys.

Usage
-----
    from integrations.llm_adapter import LLMAdapter

    llm = LLMAdapter()
    print(llm.provider)           # "gemini" (whichever was found first)
    print(llm.chat("Hello"))
    print(llm.is_available())     # True if any key is set
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Make the cloned xAI SDK importable without pip-installing it
# ---------------------------------------------------------------------------
_XAI_SDK_SRC = Path(__file__).parent.parent.parent / "libs" / "xai-sdk-python" / "src"
if str(_XAI_SDK_SRC) not in sys.path:
    sys.path.insert(0, str(_XAI_SDK_SRC))

# ---------------------------------------------------------------------------
# Provider detection
# ---------------------------------------------------------------------------
_PROVIDER_ENV_KEYS = {
    "xai":    "XAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}

_DEFAULT_MODELS = {
    "xai":    "grok-3-mini",
    "gemini": "gemini-2.0-flash",
    "claude": "claude-3-5-haiku-20241022",
    "openai": "gpt-4o-mini",
}


def _detect_provider() -> tuple[str, str]:
    """
    Return (provider_name, api_key) for the first env key that is set.
    Respects LLM_PROVIDER override.
    Raises RuntimeError if no key is found.
    """
    forced = os.environ.get("LLM_PROVIDER", "").lower()
    if forced and forced in _PROVIDER_ENV_KEYS:
        key = os.environ.get(_PROVIDER_ENV_KEYS[forced], "")
        return forced, key

    for provider, env_var in _PROVIDER_ENV_KEYS.items():
        key = os.environ.get(env_var, "")
        if key:
            return provider, key

    return "none", ""


# ---------------------------------------------------------------------------
# Per-provider backends
# ---------------------------------------------------------------------------

def _chat_xai(api_key: str, model: str, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
    try:
        from xai_sdk import Client  # type: ignore[import]
    except ImportError:
        return "[LLMAdapter/xai] xai-sdk not installed. Run: pip install -e e:/quant/libs/xai-sdk-python"

    client = Client(api_key=api_key)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    resp = client.chat.completions.create(
        model=model, messages=messages,
        max_tokens=max_tokens, temperature=temperature,
    )
    return resp.choices[0].message.content or ""


def _chat_gemini(api_key: str, model: str, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
    try:
        import google.generativeai as genai  # type: ignore[import]
    except ImportError:
        return "[LLMAdapter/gemini] google-generativeai not installed. Run: pip install google-generativeai"

    genai.configure(api_key=api_key)
    full_prompt = f"{system}\n\n{prompt}" if system else prompt
    gen_model = genai.GenerativeModel(
        model_name=model,
        generation_config=genai.types.GenerationConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
        ),
    )
    response = gen_model.generate_content(full_prompt)
    return response.text or ""


def _chat_claude(api_key: str, model: str, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
    try:
        import anthropic  # type: ignore[import]
    except ImportError:
        return "[LLMAdapter/claude] anthropic not installed. Run: pip install anthropic"

    client = anthropic.Anthropic(api_key=api_key)
    kwargs: dict[str, Any] = dict(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return resp.content[0].text if resp.content else ""


def _chat_openai(api_key: str, model: str, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
    try:
        from openai import OpenAI  # type: ignore[import]
    except ImportError:
        return "[LLMAdapter/openai] openai not installed. Run: pip install openai"

    client = OpenAI(api_key=api_key)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    resp = client.chat.completions.create(
        model=model, messages=messages,
        max_tokens=max_tokens, temperature=temperature,
    )
    return resp.choices[0].message.content or ""


_BACKENDS = {
    "xai":    _chat_xai,
    "gemini": _chat_gemini,
    "claude": _chat_claude,
    "openai": _chat_openai,
}


# ---------------------------------------------------------------------------
# Public adapter class
# ---------------------------------------------------------------------------

class LLMAdapter:
    """
    Single interface to Grok, Gemini, Claude, or ChatGPT.

    Constructor picks the provider automatically from environment variables
    unless you pass `provider` and `api_key` explicitly.

    Parameters
    ----------
    provider    : "xai" | "gemini" | "claude" | "openai" | None (auto-detect)
    api_key     : override the env-var key
    model       : override the default model for the chosen provider
    max_tokens  : maximum tokens in the reply
    temperature : sampling temperature (0 = deterministic)
    """

    def __init__(
        self,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> None:
        if provider and api_key:
            self.provider = provider.lower()
            self._api_key = api_key
        else:
            detected_provider, detected_key = _detect_provider()
            self.provider = provider.lower() if provider else detected_provider
            self._api_key = api_key or detected_key

        self.model = model or _DEFAULT_MODELS.get(self.provider, "")
        self.max_tokens = max_tokens
        self.temperature = temperature

    # ------------------------------------------------------------------
    # Core
    # ------------------------------------------------------------------

    def chat(self, prompt: str, system: str = "") -> str:
        """
        Send a prompt and return the reply as a plain string.
        Never raises — returns an error string on failure so agents keep running.
        """
        if not self._api_key:
            return (
                f"[LLMAdapter] No API key found. Set one of: "
                f"XAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY. "
                f"Prompt: {prompt[:100]}"
            )

        backend = _BACKENDS.get(self.provider)
        if backend is None:
            return f"[LLMAdapter] Unknown provider '{self.provider}'."

        try:
            return backend(
                self._api_key, self.model, system, prompt,
                self.max_tokens, self.temperature,
            )
        except Exception as exc:  # noqa: BLE001
            return f"[LLMAdapter/{self.provider}] Error: {exc}"

    def is_available(self) -> bool:
        """True if a key is set and a known provider is selected."""
        return bool(self._api_key) and self.provider in _BACKENDS

    def describe(self) -> str:
        """Human-readable provider/model string for logging."""
        if not self.is_available():
            return "LLMAdapter(no provider configured)"
        return f"LLMAdapter(provider={self.provider}, model={self.model})"

    # ------------------------------------------------------------------
    # SignalForge role shortcuts  (same names as old XAIAdapter)
    # ------------------------------------------------------------------

    def analyse_signals(self, signals_csv_text: str) -> str:
        return self.chat(
            signals_csv_text,
            system=(
                "You are a quantitative analyst. Interpret the following SignalForge "
                "daily signal output and give a concise risk/opportunity summary."
            ),
        )

    def market_commentary(self, news_text: str) -> str:
        return self.chat(
            news_text,
            system=(
                "You are a senior equity research analyst covering Indian and global "
                "markets. Summarise the following news in two paragraphs."
            ),
        )

    def solana_narrative(self, token_data: str) -> str:
        return self.chat(
            token_data,
            system=(
                "You are a crypto analyst specialising in Solana meme tokens and DeFi. "
                "Evaluate the following on-chain data and identify key risks and catalysts."
            ),
        )
