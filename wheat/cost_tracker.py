"""Cost tracking and aggregation for the Orchestrator pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic_ai.messages import ModelMessage
from pydantic_ai.usage import RunUsage


def extract_cost(result: Any) -> float:
    """Extract actual cost from OpenRouter provider_details in the response."""
    # Try new_messages first (most recent turn)
    messages = getattr(result, "new_messages", lambda: [])()
    if not messages:
        messages = getattr(result, "all_messages", lambda: [])()

    for msg in reversed(messages):
        # OpenRouterModel puts cost in provider_details on the response message
        if hasattr(msg, "provider_details") and msg.provider_details:
             if "cost" in msg.provider_details:
                 try:
                     return float(msg.provider_details["cost"])
                 except (ValueError, TypeError):
                     pass
    return 0.0


def messages_to_dicts(messages: list[ModelMessage]) -> list[dict]:
    """Serialize pydantic-ai ModelMessages to plain dicts for traces."""
    out = []
    for msg in messages:
        try:
            out.append(msg.model_dump())
        except Exception:
            out.append({"raw": str(msg)})
    return out


@dataclass
class TurnCost:
    """Aggregates token usage across all agent calls in a single turn."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    requests: int = 0
    agent_calls: list[dict] = field(default_factory=list)
    message_traces: list[dict] = field(default_factory=list)

    def add(self, label: str, usage: RunUsage, cost: float = 0.0) -> None:
        """Add usage from a single agent call."""
        inp = usage.input_tokens or 0
        out = usage.output_tokens or 0
        cr = usage.cache_read_tokens or 0
        cw = usage.cache_write_tokens or 0

        self.input_tokens += inp
        self.output_tokens += out
        self.cache_read_tokens += cr
        self.cache_write_tokens += cw
        self.total_tokens += inp + out
        self.cost_usd += cost
        self.requests += usage.requests or 0
        self.agent_calls.append({
            "agent": label,
            "input": inp,
            "output": out,
            "cache_read": cr,
            "cache_write": cw,
            "cost": cost,
        })

    def capture_trace(self, label: str, result: Any) -> None:
        """Capture full message history from a RunResult for eval traces."""
        messages = getattr(result, "all_messages", lambda: [])()
        self.message_traces.append({
            "agent": label,
            "messages": messages_to_dicts(messages),
        })

    def summary(self) -> str:
        """One-line cost summary for CLI display."""
        parts = [f"{c['agent']}:{c['input']}→{c['output']}" for c in self.agent_calls]
        cache_note = ""
        if self.cache_read_tokens > 0 or self.cache_write_tokens > 0:
            cache_note = f" cache r/w:{self.cache_read_tokens}/{self.cache_write_tokens}"
        return (
            f"${self.cost_usd:.6f} · "
            f"{self.input_tokens} in / {self.output_tokens} out"
            f"{cache_note} "
            f"({self.total_tokens} total, {self.requests} req) "
            f"[{', '.join(parts)}]"
        )
