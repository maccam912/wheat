"""Orchestrator: the main pipeline tying everything together.

Token flow per turn:
1. Pre-filter: 0 LLM tokens (Python only)
2. Router: ~100-150 tokens (small model, 1 tool max)
3a. Chat: ~150 input, ~100 output
3b. Direct: ~200 input, ~50 output (single tool dispatch)
3c. Plan: Planner (~400) + Executors (~250 each) + Solver (~550)
4. Memory extraction: ~100-200 tokens (async, non-blocking)

All phases are wrapped in Logfire spans for full observability.
Per-turn cost is aggregated from all agent calls and reported.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

import logfire

from wheat.agents import (
    build_chat_agent,
    build_memory_extractor,
    build_planner,
    build_router,
    build_solver,
    build_step_executor,
    build_summarizer,
)
from wheat.cost_tracker import TurnCost, extract_cost
from wheat.memory_filter import pre_filter_memories
from wheat.memory_manager import MemoryManager
from wheat.plan_executor import PlanExecutor

if TYPE_CHECKING:
    from wheat.memory_store import MemoryStore
    from wheat.models import StepResult
    from wheat.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

_MAX_REPLAN_ATTEMPTS = 3


class Orchestrator:
    """Memory-aware agent orchestrator with ReWOO pipeline.

    Implements the full pipeline:
      pre-filter → route → execute → post-process (memory extraction)

    Routes:
      - chat: simple conversational response
      - direct: single tool dispatch (no planning overhead)
      - plan: full ReWOO pipeline (plan → execute → solve)

    All phases emit Logfire spans for full trace visibility.
    Per-turn cost is tracked and returned alongside the response.
    """

    def __init__(
        self,
        memory_store: MemoryStore,
        tool_registry: ToolRegistry | None = None,
        model_name: str | None = None,
        max_plan_steps: int = 25,
    ) -> None:
        self.memory = memory_store
        self.tool_registry = tool_registry
        self._model_name = model_name
        self._max_plan_steps = max_plan_steps

        # Conversation summary state (rolling, updated after each turn)
        self.conversation_summary: str = ""

        # Sub-components
        self.router = build_router(
            memory_store,
            tool_names=tool_registry.tool_names if tool_registry else None,
            model_name=model_name,
        )

        extractor_agent = build_memory_extractor(model_name=model_name)
        self.memory_manager = MemoryManager(self.memory, extractor_agent)
        
        self.plan_executor = PlanExecutor(tool_registry)
        # Bind the step executor factory back to agents.py builder
        self.plan_executor.set_executor_factory(
            lambda name, desc, fn: build_step_executor(name, desc, fn, model_name=self._model_name)
        )

        tool_summary = tool_registry.tool_summary() if tool_registry else ""
        self.chat_agent = build_chat_agent(tool_summary=tool_summary, model_name=model_name)

        # ReWOO pipeline agents
        self.planner = build_planner(tool_summary or "No tools available.", model_name=model_name)
        self.solver = build_solver(model_name=model_name)
        self.summarizer = build_summarizer(model_name=model_name)

    async def run(self, user_message: str) -> tuple[str, TurnCost]:
        """Full pipeline with memory-aware pre-filtering.

        Returns (response, turn_cost) so the CLI can display cost info.

        Wrapped in a top-level Logfire span so all sub-agent traces
        (router, planner, executors, solver) are grouped together.
        """
        cost = TurnCost()

        with logfire.span(
            "orchestrator turn",
            user_message=user_message[:200],
        ) as span:
            # ── Step 0: Memory pre-filter (zero LLM cost) ──
            with logfire.span("memory pre-filter"):
                mem_context = pre_filter_memories(user_message, self.memory)

                # Build augmented message: summary + memories + user message
                summary_block = ""
                if self.conversation_summary:
                    summary_block = f"[Conversation so far: {self.conversation_summary}]\n\n"

                augmented_message = summary_block + mem_context.format_injection() + user_message
                logfire.info(
                    "pre-filter done",
                    hints_count=len(mem_context.hints),
                    token_cost=mem_context.token_cost,
                    has_summary=bool(self.conversation_summary),
                )

            # ── Step 1: Route ──
            with logfire.span("route"):
                route_result = await self.router.run(augmented_message, deps=self.memory)
                decision = route_result.output
                cost.add("router", route_result.usage(), extract_cost(route_result))
                cost.capture_trace("router", route_result)
                span.set_attribute("route", decision.route)
                span.set_attribute("tool_hint", decision.tool_hint or "")
                span.set_attribute("has_memory_action", decision.has_memory_action)

            # ── Step 1.5: Handle memory actions ──
            if decision.has_memory_action:
                with logfire.span("memory action"):
                    response = await self.memory_manager.handle_memory_action(
                        user_message, cost
                    )
                asyncio.create_task(self.memory_manager.extract_memories_background(user_message, response))
                await self._update_summary(user_message, response, cost)
                self._set_cost_attributes(span, cost)
                return response, cost

            # ── Step 2: Execute based on route ──
            if decision.route == "chat":
                with logfire.span("execute chat"):
                    response = await self._handle_chat(augmented_message, cost)
            elif decision.route == "direct" and decision.tool_hint:
                with logfire.span(
                    "execute direct",
                    tool=decision.tool_hint,
                ):
                    response = await self._handle_direct(
                        augmented_message, decision.tool_hint, cost
                    )
            elif decision.route == "plan":
                with logfire.span("execute plan"):
                    response = await self._handle_plan(augmented_message, cost)
            else:
                with logfire.span("execute fallback"):
                    response = await self._handle_chat(augmented_message, cost)

            # ── Step 3: Background memory extraction (async, non-blocking) ──
            asyncio.create_task(self.memory_manager.extract_memories_background(user_message, response))

            # ── Step 4: Update conversation summary (sync, needed for next turn) ──
            await self._update_summary(user_message, response, cost)

            # ── Report aggregated cost to Logfire span ──
            self._set_cost_attributes(span, cost)

            return response, cost

    @staticmethod
    def _set_cost_attributes(span: logfire.LogfireSpan, cost: TurnCost) -> None:
        """Set aggregated token usage on the parent Logfire span."""
        span.set_attribute("turn.input_tokens", cost.input_tokens)
        span.set_attribute("turn.output_tokens", cost.output_tokens)
        span.set_attribute("turn.cache_read_tokens", cost.cache_read_tokens)
        span.set_attribute("turn.cache_write_tokens", cost.cache_write_tokens)
        span.set_attribute("turn.total_tokens", cost.total_tokens)
        span.set_attribute("turn.requests", cost.requests)
        span.set_attribute("turn.cost_usd", cost.cost_usd)
        span.set_attribute("operation.cost", cost.cost_usd)

    # ── Conversation summary ─────────────────────────────────────

    async def _update_summary(
        self, user_message: str, response: str, cost: TurnCost
    ) -> None:
        """Update the rolling conversation summary after a turn."""
        with logfire.span("summarize"):
            summary_input = (
                f"Previous summary: {self.conversation_summary or '(none)'}\n"
                f"User: {user_message}\n"
                f"Assistant: {response}"
            )
            summary_result = await self.summarizer.run(summary_input, deps=self.memory)
            self.conversation_summary = summary_result.output.summary
            helpful_ids = summary_result.output.helpful_note_ids
            if helpful_ids:
                self.memory.record_notes_helpful(helpful_ids)
                
            cost.add("summarizer", summary_result.usage(), extract_cost(summary_result))
            cost.capture_trace("summarizer", summary_result)

    # ── Chat handler ─────────────────────────────────────────────

    async def _handle_chat(self, augmented_message: str, cost: TurnCost) -> str:
        """Handle a conversational turn. No tools needed."""
        result = await self.chat_agent.run(augmented_message, deps=self.memory)
        cost.add("chat", result.usage(), extract_cost(result))
        cost.capture_trace("chat", result)
        return result.output

    # ── Direct handler (single tool dispatch) ────────────────────

    async def _handle_direct(
        self, augmented_message: str, tool_hint: str, cost: TurnCost
    ) -> str:
        """Handle a single-tool task. No planning overhead."""
        if not self.tool_registry:
            return await self._handle_chat(augmented_message, cost)

        spec = self.tool_registry.get(tool_hint)
        if not spec:
            return await self._handle_chat(augmented_message, cost)

        if not spec.needs_llm:
            with logfire.span("direct tool (no LLM)", tool=tool_hint):
                try:
                    raw_result = await spec.function(augmented_message)
                    return str(raw_result)[:500]
                except Exception as e:
                    return f"Tool error: {e}"

        executor = self.plan_executor._get_step_executor(tool_hint)
        if not executor:
            return await self._handle_chat(augmented_message, cost)

        result = await executor.run(augmented_message, deps=self.memory)
        cost.add(f"exec:{tool_hint}", result.usage(), extract_cost(result))
        cost.capture_trace(f"exec:{tool_hint}", result)
        return result.output

    # ── Plan handler (ReWOO pipeline) ────────────────────────────

    async def _handle_plan(
        self, augmented_message: str, cost: TurnCost
    ) -> str:
        """Full ReWOO pipeline: plan → execute (parallel) → solve."""
        if not self.tool_registry or len(self.tool_registry) == 0:
            return await self._handle_chat(augmented_message, cost)

        results: dict[str, StepResult] = {}

        for attempt in range(_MAX_REPLAN_ATTEMPTS):
            with logfire.span(
                "plan attempt",
                attempt=attempt + 1,
                max_attempts=_MAX_REPLAN_ATTEMPTS,
            ):
                plan_prompt = augmented_message
                if attempt > 0 and results:
                    failures = {k: v for k, v in results.items() if v.error}
                    if failures:
                        failure_summary = "; ".join(
                            f"{k}: {v.error}" for k, v in failures.items()
                        )
                        plan_prompt = f"{augmented_message}\n\nPrior attempt failed: {failure_summary}"

                with logfire.span("planner"):
                    plan_result = await self.planner.run(plan_prompt, deps=self.memory)
                    plan = plan_result.output
                    cost.add("planner", plan_result.usage(), extract_cost(plan_result))
                    cost.capture_trace("planner", plan_result)

                    if len(plan.steps) > self._max_plan_steps:
                        logfire.warn(
                            "plan truncated",
                            original=len(plan.steps),
                            limit=self._max_plan_steps,
                        )
                        plan.steps = plan.steps[: self._max_plan_steps]

                    logfire.info(
                        "plan created",
                        step_count=len(plan.steps),
                        tools_used=[s.tool for s in plan.steps],
                    )

                with logfire.span("step execution"):
                    results = await self.plan_executor.execute_plan(plan, cost, memory_store=self.memory)

                failures = {k: v for k, v in results.items() if v.error}
                if not failures:
                    break
                logfire.warn(
                    "steps failed, replanning",
                    failed_steps=list(failures.keys()),
                )

        with logfire.span("solver"):
            solver_prompt = self.plan_executor.build_solver_prompt(augmented_message, results)
            solve_result = await self.solver.run(solver_prompt, deps=self.memory)
            cost.add("solver", solve_result.usage(), extract_cost(solve_result))
            cost.capture_trace("solver", solve_result)
            return solve_result.output

