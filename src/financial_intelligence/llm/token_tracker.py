"""Token usage and latency tracker for LLM calls."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TokenUsageStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    def record(self, prompt_tokens: int, completion_tokens: int, latency_ms: float) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_tokens += prompt_tokens + completion_tokens
        self.latencies_ms.append(latency_ms)

    def summary(self) -> dict[str, float | int]:
        avg_lat = sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_latency_ms": round(avg_lat, 2),
        }
