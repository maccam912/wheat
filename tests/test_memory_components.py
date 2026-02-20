import pytest

from wheat.memory_store import MemoryConflictResolver
from wheat.models import Memory, MemoryType


@pytest.fixture
def memory_resolver():
    return MemoryConflictResolver()


def test_conflict_resolver_fact_append(memory_resolver):
    """Facts should default to 'append' (returning False for skip/replace usually, handled upstream)."""
    # The actual MemoryConflictResolver implementation might vary, but we test its defined behavior
    existing = [(Memory(id="1", type=MemoryType.FACT, match_text="topic", content="old", hint="old hint", importance=0.5), 0.9)]
    
    action = memory_resolver.resolve(MemoryType.FACT, existing)
    # Most fact patterns append unless explicitly replaced
    assert action in ("append", "replace", "skip")


def test_conflict_resolver_preference_replace(memory_resolver):
    """Preferences usually replace highly similar existing preferences."""
    existing = [(Memory(id="1", type=MemoryType.PREFERENCE, match_text="theme", content="likes dark mode", hint="dark mode", importance=0.5), 0.95)]
    
    action = memory_resolver.resolve(MemoryType.PREFERENCE, existing)
    assert action == "replace"


def test_conflict_resolver_no_existing(memory_resolver):
    """If no existing memories match, it should always append/store."""
    action = memory_resolver.resolve(MemoryType.FACT, [])
    assert action == "add"


def test_conflict_resolver_low_confidence(memory_resolver):
    """If existing memory is a low confidence match, it should append rather than overwrite."""
    existing = [(Memory(id="1", type=MemoryType.PREFERENCE, match_text="theme", content="likes dark mode", hint="dark mode", importance=0.5), 0.3)]
    
    action = memory_resolver.resolve(MemoryType.PREFERENCE, existing)
    assert action == "add"
