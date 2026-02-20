"""Pre-LLM memory retrieval filter.

Runs in Python before any LLM call. Costs zero LLM tokens.
Embeds the user message, searches stored memories, and injects
only high-confidence matches as brief hints.
"""

from __future__ import annotations

from wheat.memory_store import MemoryStore
from wheat.models import MemoryContext, MemoryType


def pre_filter_memories(
    user_message: str,
    memory_store: MemoryStore,
    threshold: float = 0.45,
    trigger_threshold: float = 0.40,
    max_hints: int = 3,
) -> MemoryContext:
    """Pre-LLM memory retrieval. Runs in Python, costs zero LLM tokens.

    Strategy:
    - Search ALL memory types against the user message
    - Use a lower threshold for triggers (reminders are high-value,
      worth the occasional false positive)
    - Inject only the compact 'hint' field, not full content
    - Return memory IDs so the LLM can call recall_details if needed
    """
    # Search triggers with lower threshold (catch more, they're important)
    trigger_matches = memory_store.search(
        user_message,
        top_k=2,
        threshold=trigger_threshold,
        memory_types=[MemoryType.TRIGGER],
    )

    # Search facts/preferences with standard threshold
    knowledge_matches = memory_store.search(
        user_message,
        top_k=2,
        threshold=threshold,
        memory_types=[MemoryType.FACT, MemoryType.PREFERENCE],
    )

    # Merge and deduplicate, prioritizing triggers
    all_matches = trigger_matches + knowledge_matches
    seen_ids: set[str] = set()
    unique_matches = []
    for mem, score in all_matches:
        if mem.id not in seen_ids:
            seen_ids.add(mem.id)
            unique_matches.append((mem, score))

    # Cap total hints
    unique_matches = unique_matches[:max_hints]

    return MemoryContext(
        hints=[m.hint for m, _ in unique_matches],
        memory_ids=[m.id for m, _ in unique_matches],
    )
