"""Tests for the core data models."""

from wheat.models import (
    ExtractedMemory,
    Memory,
    MemoryContext,
    MemoryType,
    NewMemory,
    RouterDecision,
)


class TestMemory:
    def test_create_with_defaults(self):
        m = Memory(
            id="abc123",
            type=MemoryType.FACT,
            match_text="user's dog name",
            content="User's dog is named Luna, a golden retriever.",
            hint="Dog named Luna",
        )
        assert m.id == "abc123"
        assert m.type == MemoryType.FACT
        assert m.importance == 0.5
        assert m.access_count == 0
        assert m.expires_at is None
        assert m.last_accessed is None

    def test_create_trigger(self):
        m = Memory(
            id="tr001",
            type=MemoryType.TRIGGER,
            match_text="going to cousin's house",
            content="Remind user to bring extra cat food when visiting cousin.",
            hint="REMINDER: Bring extra cat food to cousin's house",
            importance=0.8,
        )
        assert m.type == MemoryType.TRIGGER
        assert m.importance == 0.8


class TestNewMemory:
    def test_create(self):
        nm = NewMemory(
            type="fact",
            match_text="user's favorite color",
            content="User's favorite color is blue.",
            hint="Favorite color: blue",
            importance=0.3,
        )
        assert nm.type == "fact"
        assert nm.importance == 0.3


class TestExtractedMemory:
    def test_empty(self):
        em = ExtractedMemory(should_store=False)
        assert em.memories == []
        assert not em.should_store

    def test_with_memories(self):
        em = ExtractedMemory(
            should_store=True,
            memories=[
                NewMemory(
                    type="trigger",
                    match_text="going to store",
                    content="Buy milk at the store.",
                    hint="Buy milk at the store",
                    importance=0.6,
                ),
            ],
        )
        assert len(em.memories) == 1


class TestRouterDecision:
    def test_chat_route(self):
        rd = RouterDecision(route="chat")
        assert rd.route == "chat"
        assert rd.tool_hint is None
        assert rd.has_memory_action is False

    def test_direct_with_hint(self):
        rd = RouterDecision(route="direct", tool_hint="calculate")
        assert rd.tool_hint == "calculate"

    def test_memory_action(self):
        rd = RouterDecision(route="chat", has_memory_action=True)
        assert rd.has_memory_action is True


class TestMemoryContext:
    def test_empty_injection(self):
        mc = MemoryContext()
        assert mc.format_injection() == ""
        assert mc.token_cost == 0

    def test_single_hint_injection(self):
        mc = MemoryContext(
            hints=["REMINDER: Bring cat food to cousin's house"],
            memory_ids=["abc123"],
        )
        injection = mc.format_injection()
        assert "[Relevant memories:" in injection
        assert "• REMINDER: Bring cat food" in injection
        assert mc.token_cost > 0

    def test_multiple_hints(self):
        mc = MemoryContext(
            hints=["Fact A", "Fact B", "Fact C"],
            memory_ids=["a", "b", "c"],
        )
        injection = mc.format_injection()
        assert injection.count("•") == 3

    def test_token_cost_zero_when_empty(self):
        mc = MemoryContext()
        assert mc.token_cost == 0

    def test_token_cost_positive_when_hints(self):
        mc = MemoryContext(hints=["Some important fact"], memory_ids=["x"])
        assert mc.token_cost > 0
