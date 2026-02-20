"""Core data models for the token-miserly agent.

Includes memory models (v2) and ReWOO pipeline models (v1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class MemoryType(str, Enum):
    """Types of memories the agent can store."""

    TRIGGER = "trigger"  # "When X, remind me Y"
    FACT = "fact"  # "My dog's name is Luna"
    PREFERENCE = "preference"  # "I prefer dark mode"
    EPISODIC = "episodic"  # "Last time we discussed project Phoenix"


class Memory(BaseModel):
    """A stored memory with separate fields optimized for different costs.

    - match_text: embedded for vector search (0 LLM tokens)
    - hint: injected on match (~15-25 tokens)
    - content: retrieved on explicit recall (~50-200 tokens)
    """

    id: str
    type: MemoryType

    match_text: str = Field(
        description=(
            "Text optimized for semantic matching. "
            "For triggers: the condition. For facts: the topic."
        )
    )
    content: str = Field(description="Complete memory content with all details.")
    hint: str = Field(
        description="1-line summary for context injection. Max ~15 words."
    )

    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    last_accessed: datetime | None = None
    access_count: int = 0
    expires_at: datetime | None = None


class NewMemory(BaseModel):
    """A memory extracted by the LLM, before being assigned an ID."""

    type: Literal["trigger", "fact", "preference"]
    match_text: str = Field(
        description="Short phrase for semantic matching. The condition or topic."
    )
    content: str = Field(description="Full details to store.")
    hint: str = Field(description="One-line summary, max 15 words.")
    importance: float = Field(
        ge=0.0, le=1.0, description="How important to remember. 1.0 = critical."
    )


class ExtractedMemory(BaseModel):
    """Result of the memory extraction agent."""

    should_store: bool = Field(
        description="Whether this conversation contains something worth remembering"
    )
    memories: list[NewMemory] = Field(default_factory=list)


class EssentialNote(BaseModel):
    """A user or agent-defined essential note injected into system prompts."""

    id: str
    content: str
    times_shown: int = 0
    times_helpful: int = 0


class SummarizerResult(BaseModel):
    """Output of the rolling conversation summarizer agent."""

    summary: str = Field(description="The 2-3 sentence rolling summary.")
    helpful_note_ids: list[str] = Field(
        default_factory=list,
        description="IDs of any essential notes that were particularly helpful in this turn.",
    )


class RouterDecision(BaseModel):
    """Output of the router agent."""

    route: Literal["direct", "plan", "chat"]
    tool_hint: str | None = None
    has_memory_action: bool = Field(
        default=False,
        description="True if user is asking to remember/forget something",
    )


# ---------------------------------------------------------------------------
# ReWOO pipeline models (v1 design doc)
# ---------------------------------------------------------------------------


class PlanStep(BaseModel, frozen=True):
    """A single step in a ReWOO execution plan."""

    id: str = Field(description="Step ID like E1, E2")
    tool: str = Field(description="Tool name from registry")
    input: str = Field(
        description="Input for tool. May reference prior steps as #E1, #E2 etc."
    )
    depends_on: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Step IDs that must complete before this step",
    )


class ExecutionPlan(BaseModel):
    """Output of the planner agent — a complete execution plan."""

    steps: list[PlanStep]


class StepResult(BaseModel):
    """Result of executing a single plan step."""

    step_id: str
    output: str
    error: str | None = None


@dataclass
class ScheduledMessage:
    """A scheduled message (one-off or recurring) targeting the agent or human."""

    id: str
    content: str
    target: str  # "agent" or "human"
    schedule_type: str  # "once" or "recurring"
    next_run_at: datetime
    interval_seconds: int | None = None
    end_at: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_run_at: datetime | None = None
    run_count: int = 0


@dataclass
class MemoryContext:
    """What gets injected into the user message when memories match.

    Token cost: 0 when no matches, ~25 per hint when matched.
    """

    hints: list[str] = field(default_factory=list)
    memory_ids: list[str] = field(default_factory=list)

    def format_injection(self) -> str:
        """Format as a terse block to prepend to user message."""
        if not self.hints:
            return ""
        lines = "\n".join(f"• {h}" for h in self.hints)
        return f"[Relevant memories:\n{lines}]\n\n"

    @property
    def token_cost(self) -> int:
        """Approximate token count of the injection."""
        if not self.hints:
            return 0
        # Rough estimate: 1 token per ~4 chars
        return len(self.format_injection()) // 4
