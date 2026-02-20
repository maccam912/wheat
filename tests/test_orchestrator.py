"""Tests for the Orchestrator using mocked LLM agents.

Tests verify the full pipeline including ReWOO plan/execute/solve,
without making real LLM calls.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pydantic_ai.usage import RunUsage

from wheat.memory_store import MemoryStore
from wheat.models import (
    ExecutionPlan,
    ExtractedMemory,
    Memory,
    MemoryType,
    PlanStep,
    RouterDecision,
    StepResult,
)
from wheat.orchestrator import Orchestrator
from wheat.tool_registry import ToolRegistry


def _mock_result(output, usage: RunUsage | None = None, cost: float = 0.0):
    """Create a mock agent result with .output, .usage(), and cost in provider_details."""
    mock = AsyncMock()
    mock.output = output
    mock.usage = MagicMock(return_value=usage or RunUsage())

    # Mock message with provider_details for cost extraction
    msg = MagicMock()
    msg.provider_details = {"cost": cost}
    mock.new_messages = MagicMock(return_value=[msg])
    mock.all_messages = MagicMock(return_value=[msg])

    return mock


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    db_path = str(tmp_path / "test_memories.db")
    return MemoryStore(db_path=db_path)


@pytest.fixture
def registry() -> ToolRegistry:
    """A simple tool registry with a calculator and a search tool."""
    reg = ToolRegistry()

    async def fake_calculator(expr: str) -> str:
        return "42"

    async def fake_search(query: str) -> str:
        return "The answer is 42."

    reg.register(
        name="calculator",
        description="Evaluate math expressions",
        function=fake_calculator,
        needs_llm=False,
    )
    reg.register(
        name="web_search",
        description="Search web for info",
        function=fake_search,
        needs_llm=True,
    )
    return reg


@pytest.fixture
def orchestrator(store: MemoryStore, registry: ToolRegistry) -> Orchestrator:
    return Orchestrator(memory_store=store, tool_registry=registry)


@pytest.fixture
def orchestrator_no_tools(store: MemoryStore) -> Orchestrator:
    return Orchestrator(memory_store=store)


@pytest.fixture(autouse=True)
def mock_summarizer(request):
    """Auto-mock _update_summary on all orchestrators to avoid real LLM calls.

    Tests in TestConversationSummary opt out by setting a class marker.
    """
    if request.node.get_closest_marker("no_auto_mock_summarizer"):
        yield
        return

    orchestrators = []
    for name in ("orchestrator", "orchestrator_no_tools"):
        if name in request.fixturenames:
            orchestrators.append(request.getfixturevalue(name))

    if not orchestrators:
        yield
        return

    patches = []
    for orch in orchestrators:
        p = patch.object(orch, "_update_summary", new_callable=AsyncMock)
        p.start()
        patches.append(p)
    yield
    for p in patches:
        p.stop()


class TestChatRoute:
    @pytest.mark.asyncio
    async def test_chat_returns_response(self, orchestrator: Orchestrator):
        mock_route_result = _mock_result(RouterDecision(route="chat"))
        mock_chat_result = _mock_result("Hello! How can I help you?")

        async def capture(*args, **kwargs):
            return mock_chat_result

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route_result),
            patch.object(orchestrator.chat_agent, "run", side_effect=capture),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            response, cost = await orchestrator.run("Hello there")
            assert response == "Hello! How can I help you?"
            assert cost.requests >= 0

    @pytest.mark.asyncio
    async def test_memory_action_returns_response(self, orchestrator: Orchestrator):
        """When router sets has_memory_action=True, orchestrator should delegate to memory_manager."""
        mock_route_result = _mock_result(RouterDecision(route="chat", has_memory_action=True))

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route_result),
            patch.object(orchestrator.memory_manager, "handle_memory_action", return_value="I've remembered that."),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            response, cost = await orchestrator.run(
                "Remember to remind me to bring cat food when I go to my cousin's house"
            )
            assert "remember" in response.lower()


class TestDirectRoute:
    @pytest.mark.asyncio
    async def test_direct_no_llm_tool(self, orchestrator: Orchestrator):
        """Direct route with needs_llm=False should call tool directly."""
        mock_route_result = _mock_result(
            RouterDecision(route="direct", tool_hint="calculator")
        )

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route_result),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            response, cost = await orchestrator.run("What is 6 * 7?")
            assert "42" in response

    @pytest.mark.asyncio
    async def test_direct_unknown_tool_falls_back(self, orchestrator: Orchestrator):
        """Direct route with unknown tool should fall back to chat."""
        mock_route_result = _mock_result(
            RouterDecision(route="direct", tool_hint="nonexistent_tool")
        )
        mock_chat_result = _mock_result("I'll just chat about that.")

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route_result),
            patch.object(orchestrator.chat_agent, "run", return_value=mock_chat_result),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            response, cost = await orchestrator.run("Do something weird")
            assert response == "I'll just chat about that."

    @pytest.mark.asyncio
    async def test_direct_with_llm_tool(self, orchestrator: Orchestrator):
        """Direct route with needs_llm=True should use sub-agent executor."""
        mock_route_result = _mock_result(
            RouterDecision(route="direct", tool_hint="web_search")
        )
        mock_executor_result = _mock_result("Tokyo has 14 million people.")

        executor = orchestrator.plan_executor._get_step_executor("web_search")

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route_result),
            patch.object(executor, "run", return_value=mock_executor_result),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            response, cost = await orchestrator.run("What is the population of Tokyo?")
            assert "Tokyo" in response or "14 million" in response


class TestPlanRoute:
    @pytest.mark.asyncio
    async def test_plan_pipeline(self, orchestrator: Orchestrator):
        """Full plan route: planner → executor → solver pipeline."""
        mock_route_result = _mock_result(RouterDecision(route="plan"))

        # Planner returns a 2-step plan with a calculator (no LLM)
        mock_plan_result = _mock_result(
            ExecutionPlan(
                steps=[
                    PlanStep(id="E1", tool="calculator", input="21 * 2"),
                    PlanStep(
                        id="E2",
                        tool="calculator",
                        input="#E1 + 0",
                        depends_on=["E1"],
                    ),
                ]
            )
        )

        mock_solver_result = _mock_result("The answer is 42.")

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route_result),
            patch.object(orchestrator.planner, "run", return_value=mock_plan_result),
            patch.object(orchestrator.solver, "run", return_value=mock_solver_result),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            response, cost = await orchestrator.run("Calculate 21 * 2 then add 0")
            assert response == "The answer is 42."

    @pytest.mark.asyncio
    async def test_plan_no_tools_falls_back(self, orchestrator_no_tools: Orchestrator):
        """Plan route with no tool registry should fall back to chat."""
        mock_route_result = _mock_result(RouterDecision(route="plan"))
        mock_chat_result = _mock_result("I don't have any tools to use for that.")

        with (
            patch.object(orchestrator_no_tools.router, "run", return_value=mock_route_result),
            patch.object(orchestrator_no_tools.chat_agent, "run", return_value=mock_chat_result),
            patch.object(orchestrator_no_tools.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            response, cost = await orchestrator_no_tools.run("Do a complex multi-step thing")
            assert response == "I don't have any tools to use for that."


class TestExecution:
    @pytest.mark.asyncio
    async def test_placeholder_substitution(self, orchestrator: Orchestrator):
        """#E1 placeholders should be replaced with prior step outputs."""
        from wheat.orchestrator import TurnCost

        plan = ExecutionPlan(
            steps=[
                PlanStep(id="E1", tool="calculator", input="6 * 7"),
                PlanStep(
                    id="E2",
                    tool="calculator",
                    input="#E1 + 0",
                    depends_on=["E1"],
                ),
            ]
        )

        results = await orchestrator.plan_executor.execute_plan(plan, TurnCost())
        assert "E1" in results
        assert "E2" in results
        assert results["E1"].output == "42"
        assert results["E2"].output == "42"

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error(self, orchestrator: Orchestrator):
        """Steps with unknown tools should return an error, not crash."""
        from wheat.orchestrator import TurnCost

        plan = ExecutionPlan(
            steps=[
                PlanStep(id="E1", tool="nonexistent", input="something"),
            ]
        )

        results = await orchestrator.plan_executor.execute_plan(plan, TurnCost())
        assert results["E1"].error is not None
        assert "Unknown tool" in results["E1"].error

    @pytest.mark.asyncio
    async def test_parallel_independent_steps(self, orchestrator: Orchestrator):
        """Steps without dependencies should execute in parallel."""
        from wheat.orchestrator import TurnCost

        plan = ExecutionPlan(
            steps=[
                PlanStep(id="E1", tool="calculator", input="1 + 1"),
                PlanStep(id="E2", tool="calculator", input="2 + 2"),
                PlanStep(
                    id="E3",
                    tool="calculator",
                    input="#E1 + #E2",
                    depends_on=["E1", "E2"],
                ),
            ]
        )

        results = await orchestrator.plan_executor.execute_plan(plan, TurnCost())
        assert len(results) == 3
        assert all(r.error is None for r in results.values())


class TestMemoryHintInjection:
    @pytest.mark.asyncio
    async def test_memory_hints_injected(
        self, orchestrator: Orchestrator, store: MemoryStore
    ):
        """When memories match, hints should be injected into the message."""
        store.store(
            Memory(
                id="cat01",
                type=MemoryType.TRIGGER,
                match_text="going to cousin's house",
                content="Bring extra cat food.",
                hint="REMINDER: Bring extra cat food to cousin's house",
                importance=0.8,
            )
        )

        mock_route_result = _mock_result(RouterDecision(route="chat"))
        mock_chat_result = _mock_result("Don't forget the cat food!")

        captured: list[str] = []

        async def capture(msg, **kw):
            captured.append(msg)
            return mock_chat_result

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route_result),
            patch.object(orchestrator.chat_agent, "run", side_effect=capture),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            await orchestrator.run("I'm heading to my cousin's place")
            assert len(captured) == 1
            assert "cat food" in captured[0].lower() or "cousin" in captured[0].lower()

    @pytest.mark.asyncio
    async def test_no_memories_no_injection(self, orchestrator: Orchestrator):
        """No memories → message passes through unmodified."""
        mock_route_result = _mock_result(RouterDecision(route="chat"))
        mock_chat_result = _mock_result("42")

        captured: list[str] = []

        async def capture(msg, **kw):
            captured.append(msg)
            return mock_chat_result

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route_result),
            patch.object(orchestrator.chat_agent, "run", side_effect=capture),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            await orchestrator.run("What is the meaning of life?")
            assert captured[0] == "What is the meaning of life?"


class TestTurnCost:
    def test_cost_aggregation(self):
        from wheat.orchestrator import TurnCost

        cost = TurnCost()
        cost.add("router", RunUsage(requests=1, input_tokens=100, output_tokens=50), cost=0.0001)
        cost.add("chat", RunUsage(requests=1, input_tokens=200, output_tokens=100), cost=0.0002)

        assert cost.input_tokens == 300
        assert cost.output_tokens == 150
        assert cost.total_tokens == 450
        assert cost.requests == 2
        assert len(cost.agent_calls) == 2
        assert "router" in cost.summary()
        assert "chat" in cost.summary()
        assert "$" in cost.summary()

        # Sum of explicit costs
        expected = 0.0001 + 0.0002
        assert abs(cost.cost_usd - expected) < 1e-10

    def test_cache_tokens_tracked(self):
        from wheat.orchestrator import TurnCost

        cost = TurnCost()
        # Add usage and cost together
        cost.add("agent", RunUsage(
            input_tokens=500, output_tokens=100,
            cache_read_tokens=200, cache_write_tokens=50,
        ), cost=0.0005)

        assert cost.cache_read_tokens == 200
        assert cost.cache_write_tokens == 50
        assert cost.input_tokens == 500
        assert abs(cost.cost_usd - 0.0005) < 1e-10

    def test_logfire_attributes(self):
        from unittest.mock import MagicMock
        from wheat.orchestrator import Orchestrator, TurnCost

        span = MagicMock()
        cost = TurnCost()
        cost.cost_usd = 1.2345

        Orchestrator._set_cost_attributes(span, cost)

        # Verify standard attribute
        span.set_attribute.assert_any_call("turn.cost_usd", 1.2345)
        # Verify Logfire-native attribute
        span.set_attribute.assert_any_call("operation.cost", 1.2345)


@pytest.mark.no_auto_mock_summarizer
class TestConversationSummary:
    @pytest.mark.asyncio
    async def test_summary_injected_on_followup(self, orchestrator: Orchestrator):
        """After turn 1, the summary should appear in turn 2's augmented message."""
        from wheat.models import SummarizerResult
        mock_route = _mock_result(RouterDecision(route="chat"))
        mock_chat = _mock_result("Sure, I can help with that.")
        mock_summary = _mock_result(SummarizerResult(summary="User greeted the assistant."))

        captured: list[str] = []

        async def capture_chat(msg, **kw):
            captured.append(msg)
            return mock_chat

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route),
            patch.object(orchestrator.chat_agent, "run", side_effect=capture_chat),
            patch.object(orchestrator.summarizer, "run", return_value=mock_summary),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            # Turn 1
            await orchestrator.run("Hello there")
            assert orchestrator.conversation_summary == "User greeted the assistant."

            # Turn 2 — summary from turn 1 should be injected
            await orchestrator.run("Tell me more")
            assert len(captured) == 2
            assert "[Conversation so far:" in captured[1]
            assert "User greeted" in captured[1]

    @pytest.mark.asyncio
    async def test_no_summary_on_first_turn(self, orchestrator: Orchestrator):
        """First turn should not have a summary block."""
        from wheat.models import SummarizerResult
        mock_route = _mock_result(RouterDecision(route="chat"))
        mock_chat = _mock_result("Hi!")
        mock_summary = _mock_result(SummarizerResult(summary="User said hello."))

        captured: list[str] = []

        async def capture_chat(msg, **kw):
            captured.append(msg)
            return mock_chat

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route),
            patch.object(orchestrator.chat_agent, "run", side_effect=capture_chat),
            patch.object(orchestrator.summarizer, "run", return_value=mock_summary),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            await orchestrator.run("Hello")
            assert "[Conversation so far:" not in captured[0]

    @pytest.mark.asyncio
    async def test_summary_cost_tracked(self, orchestrator: Orchestrator):
        """Summarizer cost should appear in TurnCost."""
        from wheat.models import SummarizerResult
        mock_route = _mock_result(RouterDecision(route="chat"))
        mock_chat = _mock_result("Done.")
        mock_summary = _mock_result(
            SummarizerResult(summary="Summary."),
            usage=RunUsage(requests=1, input_tokens=80, output_tokens=30),
            cost=0.0001,
        )

        with (
            patch.object(orchestrator.router, "run", return_value=mock_route),
            patch.object(orchestrator.chat_agent, "run", return_value=mock_chat),
            patch.object(orchestrator.summarizer, "run", return_value=mock_summary),
            patch.object(orchestrator.memory_manager, "extract_memories_background", new_callable=AsyncMock),
        ):
            _, cost = await orchestrator.run("Test")
            assert any(c["agent"] == "summarizer" for c in cost.agent_calls)
            assert "summarizer" in cost.summary()
