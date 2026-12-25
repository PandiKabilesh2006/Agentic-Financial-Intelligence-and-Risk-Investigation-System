"""Unified LLM client supporting OpenAI, Anthropic, and deterministic local fallback."""

from __future__ import annotations

import os
import time
from typing import Any

from financial_intelligence.llm.token_tracker import TokenUsageStats
from financial_intelligence.utils.config import LLMConfig
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)


class LLMClient:
    """Thin wrapper over OpenAI / Anthropic APIs with a deterministic offline fallback."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self.tracker = TokenUsageStats()
        self._provider = self._resolve_provider(self.config.provider)

    def _resolve_provider(self, requested: str) -> str:
        req = requested.lower()
        if req == "local_fallback":
            return "local_fallback"
        if req == "openai" and os.getenv("OPENAI_API_KEY") and not os.getenv("OPENAI_API_KEY", "").startswith("your_"):
            return "openai"
        if req == "anthropic" and os.getenv("ANTHROPIC_API_KEY") and not os.getenv("ANTHROPIC_API_KEY", "").startswith("your_"):
            return "anthropic"
        logger.warning("No valid API key found for %s; using local_fallback mode.", requested)
        return "local_fallback"

    @property
    def provider(self) -> str:
        return self._provider

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        start = time.perf_counter()
        text = ""
        p_tok = 0
        c_tok = 0

        if self._provider == "openai":
            try:
                from openai import OpenAI

                client = OpenAI()
                resp = client.chat.completions.create(
                    model=self.config.openai_model,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                text = resp.choices[0].message.content or ""
                if resp.usage:
                    p_tok = resp.usage.prompt_tokens or 0
                    c_tok = resp.usage.completion_tokens or 0
            except Exception as exc:
                logger.warning("OpenAI call failed (%s); falling back to local synthesis.", exc)
                text = self._local_synthesize(user_prompt)
        elif self._provider == "anthropic":
            try:
                import anthropic

                client = anthropic.Anthropic()
                resp = client.messages.create(
                    model=self.config.anthropic_model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                text = "".join(
                    block.text for block in resp.content if getattr(block, "type", "") == "text"
                )
                if resp.usage:
                    p_tok = resp.usage.input_tokens or 0
                    c_tok = resp.usage.output_tokens or 0
            except Exception as exc:
                logger.warning("Anthropic call failed (%s); falling back to local synthesis.", exc)
                text = self._local_synthesize(user_prompt)
        else:
            text = self._local_synthesize(user_prompt)
            p_tok = len(system_prompt.split()) + len(user_prompt.split())
            c_tok = len(text.split())

        elapsed_ms = (time.perf_counter() - start) * 1000
        self.tracker.record(p_tok, c_tok, elapsed_ms)
        return text

    @staticmethod
    def _local_synthesize(user_prompt: str) -> str:
        """Deterministic extractive synthesis when running without external LLM API."""
        lines = [ln.strip() for ln in user_prompt.splitlines() if ln.strip()]
        evidence_lines = [ln for ln in lines if ln.startswith("[") or ln.startswith("-")]
        if not evidence_lines:
            return (
                "Insufficient evidence in the retrieved context to answer this question reliably. "
                "Please provide additional documentation or structured data."
            )
        summary = "\n".join(evidence_lines[:6])
        return f"Grounded summary from retrieved evidence:\n{summary}"
