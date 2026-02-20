"""Memory management and resolution for the Orchestrator."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import logfire

from wheat.memory_store import MAX_MEMORIES, MemoryConflictResolver, MemoryStore
from wheat.models import Memory, MemoryType

if TYPE_CHECKING:
    from pydantic_ai import Agent

    from wheat.cost_tracker import TurnCost
    from wheat.models import ExtractedMemory

logger = logging.getLogger(__name__)


class MemoryManager:
    """Handles memory extraction, storage, and conflict resolution."""

    def __init__(
        self,
        memory_store: MemoryStore,
        memory_extractor_agent: Agent[None, ExtractedMemory],
    ) -> None:
        self.memory = memory_store
        self.extractor = memory_extractor_agent
        self._conflict_resolver = MemoryConflictResolver()

    async def handle_memory_action(
        self, user_message: str, cost: TurnCost
    ) -> str:
        """Handle explicit 'remember this' or 'forget that' requests."""
        # Use absolute import inside function to avoid circular imports if any, 
        # though cost_tracker is independent now
        result = await self.extractor.run(
            f"The user said: {user_message}\nExtract what they want remembered."
        )
        cost.add("memory_extractor", result.usage(), getattr(result, "cost", 0.0))
        extracted = result.output

        if not extracted.should_store or not extracted.memories:
            return (
                "I didn't find anything specific to remember from that. "
                "Could you clarify?"
            )

        stored_hints: list[str] = []
        for mem in extracted.memories:
            existing = self.memory.search(
                mem.match_text, top_k=1, threshold=0.80
            )
            action = self._conflict_resolver.resolve(mem.type, existing)

            if action == "skip":
                continue

            if action == "replace" and existing:
                self.memory.delete(existing[0][0].id)

            memory_obj = Memory(
                id=MemoryStore.generate_id(),
                type=MemoryType(mem.type),
                match_text=mem.match_text,
                content=mem.content,
                hint=mem.hint,
                importance=mem.importance,
            )
            self.memory.store(memory_obj)
            stored_hints.append(mem.hint)

        if self.memory.count() > MAX_MEMORIES:
            self.memory.prune_least_important(keep=MAX_MEMORIES - 100)

        if not stored_hints:
            return "I already have that memorized!"

        formatted = ", ".join(stored_hints)
        return f"Got it, I'll remember: {formatted}"

    async def extract_memories_background(
        self, user_message: str, response: str
    ) -> None:
        """Background memory extraction. Non-blocking."""
        try:
            with logfire.span("background memory extraction"):
                conversation = f"User: {user_message}\nAssistant: {response}"
                result = await self.extractor.run(conversation)
                extracted = result.output

                if not extracted.should_store:
                    return

                for mem in extracted.memories:
                    existing = self.memory.search(
                        mem.match_text, top_k=1, threshold=0.85
                    )
                    if existing:
                        continue

                    memory_obj = Memory(
                        id=MemoryStore.generate_id(),
                        type=MemoryType(mem.type),
                        match_text=mem.match_text,
                        content=mem.content,
                        hint=mem.hint,
                        importance=mem.importance,
                    )
                    self.memory.store(memory_obj)

                if self.memory.count() > MAX_MEMORIES:
                    self.memory.prune_least_important(keep=MAX_MEMORIES - 100)

        except Exception:  # noqa: BLE001
            pass  # Memory extraction failure is non-critical
