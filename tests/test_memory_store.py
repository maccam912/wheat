"""Tests for the MemoryStore.

Uses a temporary SQLite DB and real sentence-transformers embeddings.
These tests are non-trivial because they exercise actual semantic similarity.
"""

from __future__ import annotations

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from wheat.memory_store import MemoryStore
from wheat.models import Memory, MemoryType


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    """Create a MemoryStore with a temporary DB."""
    db_path = str(tmp_path / "test_memories.db")
    return MemoryStore(db_path=db_path)


@pytest.fixture
def cat_food_memory() -> Memory:
    """The canonical cat food trigger from the design doc."""
    return Memory(
        id="cat01",
        type=MemoryType.TRIGGER,
        match_text="going to cousin's house",
        content="Remind user to bring extra cat food when visiting cousin.",
        hint="REMINDER: Bring extra cat food to cousin's house",
        importance=0.8,
    )


@pytest.fixture
def dog_fact_memory() -> Memory:
    return Memory(
        id="dog01",
        type=MemoryType.FACT,
        match_text="user's dog name",
        content="User's dog is named Luna, a golden retriever.",
        hint="Dog named Luna",
        importance=0.5,
    )


class TestStoreAndRetrieve:
    def test_store_and_get(self, store: MemoryStore, cat_food_memory: Memory):
        store.store(cat_food_memory)
        retrieved = store.get("cat01")
        assert retrieved is not None
        assert retrieved.id == "cat01"
        assert retrieved.type == MemoryType.TRIGGER
        assert retrieved.hint == "REMINDER: Bring extra cat food to cousin's house"

    def test_get_nonexistent(self, store: MemoryStore):
        assert store.get("doesnotexist") is None

    def test_count(self, store: MemoryStore, cat_food_memory: Memory, dog_fact_memory: Memory):
        assert store.count() == 0
        store.store(cat_food_memory)
        assert store.count() == 1
        store.store(dog_fact_memory)
        assert store.count() == 2


class TestSemanticSearch:
    def test_similar_query_matches(self, store: MemoryStore, cat_food_memory: Memory):
        """'cousin's place' should match 'cousin's house' (high similarity)."""
        store.store(cat_food_memory)
        results = store.search("heading to my cousin's place", threshold=0.3)
        assert len(results) >= 1
        mem, score = results[0]
        assert mem.id == "cat01"
        assert score > 0.3

    def test_unrelated_query_no_match(self, store: MemoryStore, cat_food_memory: Memory):
        """A completely unrelated query should not match."""
        store.store(cat_food_memory)
        results = store.search(
            "quantum mechanics lecture notes", threshold=0.5
        )
        assert len(results) == 0

    def test_type_filter(
        self, store: MemoryStore, cat_food_memory: Memory, dog_fact_memory: Memory
    ):
        """Filtering by memory type should only return matching types."""
        store.store(cat_food_memory)
        store.store(dog_fact_memory)

        # Only triggers
        trigger_results = store.search(
            "visiting family", threshold=0.1, memory_types=[MemoryType.TRIGGER]
        )
        for mem, _ in trigger_results:
            assert mem.type == MemoryType.TRIGGER

    def test_top_k_limit(self, store: MemoryStore):
        """top_k should cap the number of results."""
        for i in range(5):
            store.store(
                Memory(
                    id=f"fact{i:02d}",
                    type=MemoryType.FACT,
                    match_text=f"interesting fact number {i}",
                    content=f"Content {i}",
                    hint=f"Fact {i}",
                    importance=0.5,
                )
            )
        results = store.search("interesting facts", top_k=2, threshold=0.1)
        assert len(results) <= 2


class TestExpiry:
    def test_expired_memories_excluded(self, store: MemoryStore):
        """Expired memories should not appear in search results."""
        expired = Memory(
            id="exp01",
            type=MemoryType.TRIGGER,
            match_text="temporary reminder",
            content="This has expired.",
            hint="Expired reminder",
            importance=0.5,
            expires_at=datetime.now(timezone.utc) - timedelta(days=1),
        )
        store.store(expired)
        results = store.search("temporary reminder", threshold=0.1)
        assert len(results) == 0


class TestMaintenance:
    def test_forget_old(self, store: MemoryStore):
        """forget_old should prune low-importance old memories."""
        old_unimportant = Memory(
            id="old01",
            type=MemoryType.FACT,
            match_text="old unimportant thing",
            content="Not important",
            hint="Old thing",
            importance=0.1,
            created_at=datetime.now(timezone.utc) - timedelta(days=365),
        )
        recent_important = Memory(
            id="new01",
            type=MemoryType.FACT,
            match_text="new important thing",
            content="Very important",
            hint="New thing",
            importance=0.9,
        )
        store.store(old_unimportant)
        store.store(recent_important)

        deleted = store.forget_old(max_age_days=90, min_importance=0.3)
        assert deleted == 1
        assert store.count() == 1
        assert store.get("new01") is not None

    def test_prune_least_important(self, store: MemoryStore):
        """prune_least_important should remove the least important memories."""
        for i in range(10):
            store.store(
                Memory(
                    id=f"m{i:02d}",
                    type=MemoryType.FACT,
                    match_text=f"memory {i}",
                    content=f"Content {i}",
                    hint=f"Hint {i}",
                    importance=i / 10,
                )
            )
        assert store.count() == 10

        deleted = store.prune_least_important(keep=5)
        assert deleted == 5
        assert store.count() == 5

    def test_delete(self, store: MemoryStore, cat_food_memory: Memory):
        store.store(cat_food_memory)
        assert store.count() == 1
        assert store.delete("cat01") is True
        assert store.count() == 0
        assert store.delete("cat01") is False


class TestEssentialNotes:
    def test_add_and_get(self, store: MemoryStore):
        note_id1 = store.add_essential_note("This is the first note.")
        note_id2 = store.add_essential_note("This is the second note.")
        
        notes = store.get_essential_notes()
        assert len(notes) == 2
        assert any(n.id == note_id1 and n.content == "This is the first note." for n in notes)
        assert any(n.id == note_id2 and n.content == "This is the second note." for n in notes)

    def test_max_10_notes(self, store: MemoryStore):
        for i in range(10):
            store.add_essential_note(f"Note {i}")
            
        with pytest.raises(ValueError, match="Maximum of 10"):
            store.add_essential_note("Note 11")

    def test_remove_essential_note(self, store: MemoryStore):
        note_id = store.add_essential_note("Remove me")
        assert len(store.get_essential_notes()) == 1
        
        assert store.remove_essential_note(note_id) is True
        assert len(store.get_essential_notes()) == 0
        
        # Test removing a non-existent note
        assert store.remove_essential_note(note_id) is False

    def test_record_metrics(self, store: MemoryStore):
        note_id = store.add_essential_note("Metrics test")
        
        store.record_notes_shown([note_id])
        store.record_notes_shown([note_id])
        store.record_notes_helpful([note_id])
        
        notes = store.get_essential_notes()
        assert len(notes) == 1
        assert notes[0].times_shown == 2
        assert notes[0].times_helpful == 1
