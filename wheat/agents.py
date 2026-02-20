"""Pydantic-AI agent definitions for the token-miserly architecture.

All agents use OpenRouter (OpenAI-compatible) with cheap models.
The key principle: each agent has minimal tools and terse instructions
to keep per-call token cost as low as possible.
"""

from __future__ import annotations

import os
from datetime import date
from typing import Any, Callable

from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.providers.openrouter import OpenRouterProvider

from wheat.memory_store import MemoryStore
from wheat.models import ExecutionPlan, ExtractedMemory, RouterDecision

# ---------------------------------------------------------------------------
# Model configuration — OpenRouter via OpenAI-compatible API
# ---------------------------------------------------------------------------

# Provide a fallback default, but encourage loading from environment vars.
DEFAULT_MODEL = os.getenv("WHEAT_DEFAULT_MODEL", "z-ai/glm-5")

class AgentFactory:
    """Centralized factory for creating pre-configured Agents."""

    @staticmethod
    def _openrouter_model(model_name: str | None = None) -> OpenRouterModel:
        """Create a pydantic-ai OpenRouterModel with usage tracking enabled."""
        provider = OpenRouterProvider(
            api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        )
        # Enable usage tracking to get cost data in response
        settings = OpenRouterModelSettings(openrouter_usage={"include": True})
        return OpenRouterModel(model_name or DEFAULT_MODEL, provider=provider, settings=settings)

    @classmethod
    def create(cls, output_type: Any = str, **kwargs) -> Agent:
        """Create an agent with the configured OpenRouter model."""
        model_name = kwargs.pop("model_name", None)
        model = cls._openrouter_model(model_name)
        
        # Inject today's date into the instructions
        instructions = kwargs.get("instructions", "")
        if isinstance(instructions, str):
            kwargs["instructions"] = f"The current date is: {date.today().isoformat()}\n\n{instructions}"
            
        agent = Agent(model, output_type=output_type, **kwargs)

        @agent.system_prompt
        def add_essential_notes(ctx: RunContext[Any]) -> str:
            if ctx.deps is not None and hasattr(ctx.deps, 'get_essential_notes'):
                notes = ctx.deps.get_essential_notes()
                if not notes:
                    return ""
                
                # Record times shown once per prompt format
                ctx.deps.record_notes_shown([n.id for n in notes])
                
                lines = ["\n[ESSENTIAL NOTES]"]
                for n in notes:
                    pct = 0
                    if n.times_shown > 0:
                        pct = int((n.times_helpful / n.times_shown) * 100)
                    lines.append(f"ID: {n.id} | Helpful: {pct}% of the time | Content: {n.content}")
                return "\n".join(lines)
            return ""

        return agent


# ---------------------------------------------------------------------------
# Recall tool (shared across agents that need memory access)
# ---------------------------------------------------------------------------


def make_recall_tool(memory_store: MemoryStore) -> Any:
    """Create a recall_details tool bound to a memory store.

    This is the ONE memory tool exposed to the LLM. ~20 tokens for
    its definition. Only called when the hint is insufficient.
    """

    async def recall_details(memory_id: str) -> str:
        """Get full memory details by ID. Use when the hint needs elaboration."""
        mem = memory_store.get(memory_id)
        if mem:
            return mem.content
        return "Memory not found."

    return recall_details


# ---------------------------------------------------------------------------
# Router agent
# ---------------------------------------------------------------------------


def build_router(
    memory_store: MemoryStore,
    tool_names: list[str] | None = None,
    model_name: str | None = None,
) -> Agent[None, RouterDecision]:
    """Build the router agent.

    Classifies user messages as direct|plan|chat and detects memory actions.
    Has access to recall_details for when memory hints need expansion.
    Token cost: ~100-150 per call.
    """
    recall_tool = make_recall_tool(memory_store)

    tools_line = ""
    if tool_names:
        tools_line = f"\nAvailable tools: {', '.join(tool_names)}. Set tool_hint to the tool name for direct routes."

    return AgentFactory.create(
        output_type=RouterDecision,
        model_name=model_name,
        instructions=(
            "Classify the user request.\n"
            "- 'direct': answerable with one tool call or from knowledge\n"
            "- 'plan': needs multiple steps or tools\n"
            "- 'chat': conversational, no tools needed\n"
            "Set has_memory_action=true if user asks you to remember or forget something.\n"
            "If memory hints are shown, incorporate them naturally."
            f"{tools_line}"
        ),
        tools=[recall_tool],
    )


# ---------------------------------------------------------------------------
# Memory extraction agent (runs async after conversation)
# ---------------------------------------------------------------------------


def build_memory_extractor(
    model_name: str | None = None,
) -> Agent[None, ExtractedMemory]:
    """Build the memory extraction agent.

    Runs AFTER the response is sent (non-blocking).
    Uses a cheap model to scan for implicit memories.
    Token cost: ~100-200 per call.
    """
    return AgentFactory.create(
        output_type=ExtractedMemory,
        model_name=model_name,
        instructions=(
            "Extract memories from this conversation that the user would want "
            "remembered across sessions. Types:\n"
            "- trigger: 'when X happens, do Y' (match_text = the trigger condition)\n"
            "- fact: biographical or contextual facts (match_text = the topic)\n"
            "- preference: user preferences (match_text = the domain)\n"
            "Be selective. Only extract genuinely useful long-term information.\n"
            "The hint field must be under 15 words — it's used for compact context injection."
        ),
    )


# ---------------------------------------------------------------------------
# Chat agent (for conversational turns)
# ---------------------------------------------------------------------------


def build_chat_agent(
    tool_summary: str = "",
    model_name: str | None = None,
) -> Agent[None, str]:
    """Build the simple chat agent.

    Handles conversational turns that don't need tools.
    Token cost: ~150 input, ~100 output.
    """
    tools_note = ""
    if tool_summary:
        tools_note = (
            f"\nYou have access to these tools via multi-step mode: "
            f"{tool_summary}. If the user asks about something that needs "
            "a tool, let them know you can help with that."
        )

    return AgentFactory.create(
        output_type=str,
        model_name=model_name,
        instructions=(
            "You are a helpful, friendly assistant. "
            "If memory hints are shown in square brackets at the start of the "
            "message, incorporate them naturally into your response. "
            "Be concise."
            f"{tools_note}"
        ),
    )


# ---------------------------------------------------------------------------
# Conversation summarizer (runs after each turn)
# ---------------------------------------------------------------------------


def build_summarizer(model_name: str | None = None) -> Agent[None, Any]:
    """Build the conversation summarizer agent.

    Produces a terse 2-3 sentence rolling summary after each turn, plus tracks helpful notes.
    The summary is injected into subsequent turns so the model can
    resolve follow-up references like "what about the second one?".
    Token cost: ~100-150 per call.
    """
    from wheat.models import SummarizerResult
    return AgentFactory.create(
        output_type=SummarizerResult,
        model_name=model_name,
        instructions=(
            "Produce a 2-3 sentence summary of the conversation so far. "
            "Include key topics, decisions, entities, and any lists or options discussed. "
            "Focus on details needed to resolve follow-up references "
            "(e.g. 'the second one', 'that idea', 'what you said earlier'). "
            "Also, if any essential notes (listed in [ESSENTIAL NOTES]) were particularly helpful "
            "in guiding your/user's actions in this turn, include their IDs in helpful_note_ids. "
            "Be concise. No preamble."
        ),
    )


# ---------------------------------------------------------------------------
# ReWOO pipeline agents (v1 design doc)
# ---------------------------------------------------------------------------


def build_planner(
    tool_summary: str,
    model_name: str | None = None,
) -> Agent[None, ExecutionPlan]:
    """Build the planner agent.

    Plans all steps in one pass using #E1, #E2 placeholders.
    No tools registered — the planner reasons, it doesn't execute.
    Token cost: ~300 input, ~100 output (Sonnet).
    """
    return AgentFactory.create(
        output_type=ExecutionPlan,
        model_name=model_name,
        instructions=(
            "Create a minimal execution plan. Use #E1, #E2 etc. "
            "as placeholders for prior step outputs.\n"
            f"Available tools:\n{tool_summary}\n"
            "Minimize steps. Identify parallelizable steps via depends_on."
        ),
    )


def build_solver(model_name: str | None = None) -> Agent[None, str]:
    """Build the solver agent.

    Synthesizes step results into a clear, complete answer.
    Sees only: original task + compressed step results.
    Token cost: ~400 input, ~150 output (Sonnet).
    """
    return AgentFactory.create(
        output_type=str,
        model_name=model_name,
        instructions=(
            "Synthesize step results into a clear, complete answer. "
            "Be thorough yet concise. No meta-commentary about your process."
        ),
    )


def build_step_executor(
    tool_name: str,
    tool_desc: str,
    tool_fn: Callable[..., Any],
    model_name: str | None = None,
) -> Agent[None, str]:
    """Build a minimal sub-agent for a single tool type.

    The actual tool function is registered as a pydantic-ai Tool so
    the LLM can call it. Each tool gets its own executor with a
    static, cacheable prompt.
    Token cost: ~200 input, ~50 output.
    """
    return AgentFactory.create(
        output_type=str,
        model_name=model_name,
        tools=[Tool(tool_fn, name=tool_name, description=tool_desc)],
        instructions=(
            f"You have access to the '{tool_name}' tool. "
            "Use it to answer the user's request. "
            "Return the result clearly and concisely. No preamble."
        ),
    )
