"""Lightweight tool registry with compressed descriptions.

Tools registered here are available to the planner agent.
Descriptions are kept terse to minimize token cost per tool definition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolEntry:
    """A registered tool with its compressed description."""

    name: str
    description: str  # Terse, ~10-20 words max
    function: Callable[..., Any]
    needs_llm: bool = True  # False = skip LLM, call handler directly (0 tokens)


class ToolRegistry:
    """Registry of tools the agent can use.

    Stores tools with compressed descriptions so the planner sees
    a compact summary (~20 tokens/tool instead of ~100+).
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolEntry] = {}

    def register(
        self,
        name: str,
        description: str,
        function: Callable[..., Any],
        needs_llm: bool = True,
    ) -> None:
        """Register a tool with a compressed description."""
        self._tools[name] = ToolEntry(
            name=name, description=description, function=function,
            needs_llm=needs_llm,
        )

    def get(self, name: str) -> ToolEntry | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def tool_summary(self) -> str:
        """Generate a compact tool list for the planner.

        Format: one tool per line, "name: description".
        Keeps planner prompt lean.
        """
        if not self._tools:
            return "No tools available."
        return "\n".join(
            f"- {t.name}: {t.description}" for t in self._tools.values()
        )

    @property
    def tool_names(self) -> list[str]:
        """List of registered tool names."""
        return list(self._tools.keys())

    def __len__(self) -> int:
        return len(self._tools)
