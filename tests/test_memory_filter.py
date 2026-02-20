"""Tests for the memory pre-filter."""

from __future__ import annotations

from pathlib import Path

import pytest

from wheat.memory_filter import pre_filter_memories
from wheat.memory_store import MemoryStore
from wheat.models import Memory, MemoryType


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    db_path = str(tmp_path / "test_memories.db")
    return MemoryStore(db_path=db_path)


class TestPreFilterMemories:
    def test_no_memories_returns_empty(self, store: MemoryStore):
        ctx = pre_filter_memories("hello there", store)
        assert ctx.hints == []
        assert ctx.memory_ids == []
        assert ctx.format_injection() == ""
        assert ctx.token_cost == 0

    def test_matching_trigger_injected(self, store: MemoryStore):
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
        ctx = pre_filter_memories(
            "I'm heading to my cousin's place this weekend", store
        )
        assert len(ctx.hints) >= 1
        assert "cat food" in ctx.hints[0].lower()
        assert "cat01" in ctx.memory_ids

    def test_unrelated_message_no_injection(self, store: MemoryStore):
        store.store(
            Memory(
                id="cat01",
                type=MemoryType.TRIGGER,
                match_text="going to cousin's house",
                content="Bring extra cat food.",
                hint="REMINDER: Bring extra cat food",
                importance=0.8,
            )
        )
        ctx = pre_filter_memories(
            "What is the speed of light?",
            store,
            threshold=0.6,
            trigger_threshold=0.55,
        )
        assert len(ctx.hints) == 0

    def test_max_hints_cap(self, store: MemoryStore):
        """Should not exceed max_hints regardless of matches."""
        for i in range(10):
            store.store(
                Memory(
                    id=f"f{i:02d}",
                    type=MemoryType.FACT,
                    match_text=f"interesting fact about number {i}",
                    content=f"Content {i}",
                    hint=f"Fact {i}",
                    importance=0.5,
                )
            )
        ctx = pre_filter_memories(
            "tell me interesting facts about numbers",
            store,
            threshold=0.1,
            max_hints=3,
        )
        assert len(ctx.hints) <= 3

    def test_triggers_use_lower_threshold(self, store: MemoryStore):
        """Triggers should match at a lower threshold than facts."""
        store.store(
            Memory(
                id="tr01",
                type=MemoryType.TRIGGER,
                match_text="going to the gym",
                content="Bring water bottle.",
                hint="REMINDER: Bring water bottle to gym",
                importance=0.7,
            )
        )
        # With a high fact threshold but lower trigger threshold,
        # the trigger should still match
        ctx = pre_filter_memories(
            "heading to the gym after work",
            store,
            threshold=0.9,       # Very high for facts
            trigger_threshold=0.25,  # Low for triggers
        )
        # The trigger should match even with the high fact threshold
        assert any("tr01" in mid for mid in ctx.memory_ids)
