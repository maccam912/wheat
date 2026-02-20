"""Plan execution and DAG scheduling for the Orchestrator pipeline."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

import logfire

from wheat.cost_tracker import extract_cost
from wheat.models import PlanStep, StepResult

if TYPE_CHECKING:
    from pydantic_ai import Agent

    from wheat.cost_tracker import TurnCost
    from wheat.models import ExecutionPlan
    from wheat.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


class PlanExecutor:
    """Handles the execution of a multi-step ExecutionPlan as a DAG."""

    def __init__(self, tool_registry: ToolRegistry | None = None) -> None:
        self.tool_registry = tool_registry
        self._step_executors: dict[str, Agent] = {}
        # Allows testing to inject a mock factory
        self._executor_factory = None

    def set_executor_factory(self, factory_func: Any) -> None:
        """Set a factory function for creating step executor agents."""
        self._executor_factory = factory_func

    def _get_step_executor(self, tool_name: str) -> Agent | None:
        """Get or create a sub-agent executor for a specific tool."""
        if tool_name not in self._step_executors:
            if not self.tool_registry or not self._executor_factory:
                return None
            spec = self.tool_registry.get(tool_name)
            if not spec:
                return None
            self._step_executors[tool_name] = self._executor_factory(
                tool_name, spec.description, spec.function
            )
        return self._step_executors[tool_name]

    async def execute_plan(
        self, plan: ExecutionPlan, cost: TurnCost, memory_store: Any = None
    ) -> dict[str, StepResult]:
        """Execute plan steps with dependency-aware parallelism (DAG execution)."""
        results: dict[str, StepResult] = {}
        remaining = set(plan.steps)
        in_progress: set[asyncio.Task] = set()
        task_to_step: dict[asyncio.Task, PlanStep] = {}

        # Loop until all steps are completed
        while remaining or in_progress:
             # Find steps that are ready to run (dependencies satisfied)
            ready_steps = [
                s for s in remaining
                if all(d in results for d in s.depends_on)
            ]

            # If nothing is ready and nothing is in progress, we have a cycle or unresolvable dep
            if not ready_steps and not in_progress and remaining:
                # Forcefully pick one to break the deadlock (fallback behavior)
                logger.warning("Deadlock detected in plan execution DAG, forcing execution of first remaining step.")
                ready_steps = [list(remaining)[0]]

            # Schedule ready steps
            for step in ready_steps:
                remaining.remove(step)
                task = asyncio.create_task(self._execute_single_step(step, results, cost, memory_store))
                in_progress.add(task)
                task_to_step[task] = step

            if not in_progress:
                break

             # Wait for at least one task to complete
            done, _ = await asyncio.wait(
                in_progress, return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                in_progress.remove(task)
                step = task_to_step.pop(task)
                try:
                    result = task.result()
                    results[step.id] = result
                except Exception as e:
                    # Catch unhandled coroutine exceptions
                    logger.error("Plan step task generic exception", exc_info=e)
                    results[step.id] = StepResult(step_id=step.id, output="", error=str(e))

        return results

    async def _execute_single_step(
        self,
        step: PlanStep,
        prior_results: dict[str, StepResult],
        cost: TurnCost,
        memory_store: Any = None,
    ) -> StepResult:
        """Execute a single plan step, substituting #ID variables from prior results."""
        with logfire.span("step {step_id}", step_id=step.id, tool=step.tool):
            # Substitute placeholders
            input_text = step.input
            for step_id, result in prior_results.items():
                 # Handle cases gracefully where a prior step errored
                 val = result.output if not result.error else f"[ERROR in {step_id}: {result.error}]"
                 input_text = input_text.replace(f"#{step_id}", val)

            if not self.tool_registry:
                return StepResult(
                    step_id=step.id, output="", error="No tool registry"
                )

            spec = self.tool_registry.get(step.tool)
            if not spec:
                return StepResult(
                    step_id=step.id, output="", error=f"Unknown tool: {step.tool}"
                )

            try:
                if not spec.needs_llm:
                    logfire.info("direct execution (0 tokens)", tool=step.tool)
                    raw_result = await spec.function(input_text)
                    return StepResult(
                        step_id=step.id, output=str(raw_result)[:500]
                    )

                executor = self._get_step_executor(step.tool)
                if not executor:
                    return StepResult(
                        step_id=step.id,
                        output="",
                        error=f"Could not create executor for: {step.tool}",
                    )

                result = await executor.run(input_text, deps=memory_store)
                cost.add(f"exec:{step.tool}", result.usage(), extract_cost(result))
                cost.capture_trace(f"exec:{step.tool}", result)
                output = (
                    result.output
                    if isinstance(result.output, str)
                    else str(result.output)
                )
                return StepResult(step_id=step.id, output=output[:500])

            except Exception as e:
                logfire.error("step failed", step_id=step.id, error=str(e))
                return StepResult(step_id=step.id, output="", error=str(e))

    def build_solver_prompt(
        self,
        original_request: str,
        results: dict[str, StepResult],
    ) -> str:
        """Build a compact prompt for the solver summarizing step outputs."""
        parts = [f"Task: {original_request}\n\nResults:"]
        for step_id, result in results.items():
            if result.error:
                parts.append(f"{step_id}: ERROR - {result.error}")
            else:
                parts.append(f"{step_id}: {result.output}")
        return "\n".join(parts)
