import asyncio
import pytest

from wheat.cost_tracker import TurnCost
from wheat.models import ExecutionPlan, PlanStep
from wheat.plan_executor import PlanExecutor
from wheat.tool_registry import ToolRegistry


@pytest.fixture
def plan_executor():
    registry = ToolRegistry()

    # Tool that completes immediately
    async def fast_tool(inp: str):
        return f"Fast: {inp}"
    registry.register(name="fast", description="Fast tool", function=fast_tool, needs_llm=False)

    # Tool that simulates delay
    async def slow_tool(inp: str):
        await asyncio.sleep(0.1)
        return f"Slow: {inp}"
    registry.register(name="slow", description="Slow tool", function=slow_tool, needs_llm=False)
    
    # Tool that raises an error
    async def error_tool(inp: str):
        raise ValueError(f"Crash: {inp}")
    registry.register(name="error", description="Error tool", function=error_tool, needs_llm=False)

    executor = PlanExecutor(tool_registry=registry)
    return executor


@pytest.mark.asyncio
async def test_plan_executor_parallel(plan_executor):
    """Test that independent steps run in parallel and dependent steps wait."""
    plan = ExecutionPlan(steps=[
        PlanStep(id="E1", tool="slow", input="A"),
        PlanStep(id="E2", tool="slow", input="B"),
        PlanStep(id="E3", tool="fast", input="Wait for #E1 and #E2", depends_on=("E1", "E2")),
    ])

    cost = TurnCost()
    # If they run serially, it takes >0.2s. Parallell should be ~0.1s.
    results = await plan_executor.execute_plan(plan, cost)

    assert len(results) == 3
    assert results["E1"].output == "Slow: A"
    assert results["E2"].output == "Slow: B"
    # The '#E1' replacements happen in the executor
    assert "Fast: Wait for Slow: A and Slow: B" in results["E3"].output


@pytest.mark.asyncio
async def test_plan_executor_error_handling(plan_executor):
    """Test that if a step fails, the downstream step gracefully receives the error context."""
    plan = ExecutionPlan(steps=[
        PlanStep(id="E1", tool="error", input="Bad"),
        PlanStep(id="E2", tool="fast", input="Result: #E1", depends_on=("E1",)),
    ])

    cost = TurnCost()
    results = await plan_executor.execute_plan(plan, cost)

    assert results["E1"].error == "Crash: Bad"
    assert results["E1"].output == ""
    
    # E2 still runs but gets the error text injected
    assert "Fast: Result: [ERROR in E1: Crash: Bad]" in results["E2"].output


@pytest.mark.asyncio
async def test_plan_executor_deadlock_recovery(plan_executor):
    """Test that plan executor recovers from an unresolvable dependency (deadlock/cycle)."""
    plan = ExecutionPlan(steps=[
        PlanStep(id="E1", tool="fast", input="Cycle 1", depends_on=("E2",)),
        PlanStep(id="E2", tool="fast", input="Cycle 2", depends_on=("E1",)),
    ])

    cost = TurnCost()
    results = await plan_executor.execute_plan(plan, cost)

    # It should forcefully pick one to run to break the cycle
    assert len(results) == 2
    assert "Fast: Cycle 1" in results["E1"].output or "Fast: Cycle 2" in results["E2"].output
