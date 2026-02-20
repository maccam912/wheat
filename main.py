"""Interactive CLI for the token-miserly agent."""

from __future__ import annotations

import asyncio

import logfire
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from wheat.memory_store import MemoryStore
from wheat.message_sender import CliMessageSender
from wheat.orchestrator import Orchestrator
from wheat.scheduler import Scheduler
from wheat.tool_registry import ToolRegistry
from wheat.tools import register_builtin_tools

from dotenv import load_dotenv

load_dotenv()

# ── Logfire tracing ──────────────────────────────────────────────
logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()

console = Console()


async def run_cli() -> None:
    """Run the interactive CLI loop."""
    console.print(
        Panel(
            "[bold cyan]Wheat[/] — Token-Miserly Agent v2\n"
            "[dim]Type your message. Use Ctrl+C to exit.[/dim]",
            border_style="cyan",
        )
    )

    # Initialize components
    memory_store = MemoryStore(db_path="memories.db")
    sender = CliMessageSender(console)
    scheduler = Scheduler(db_path="memories.db")
    tool_registry = ToolRegistry()
    register_builtin_tools(tool_registry, memory_store, scheduler=scheduler, sender=sender)
    orchestrator = Orchestrator(
        memory_store=memory_store, tool_registry=tool_registry
    )
    scheduler.set_orchestrator(orchestrator)
    scheduler.set_sender(sender)

    # Start scheduler background loop
    scheduler_task = asyncio.create_task(scheduler.start())

    mem_count = memory_store.count()
    if mem_count > 0:
        console.print(f"[dim]Loaded {mem_count} memories from previous sessions.[/dim]\n")

    try:
        while True:
            try:
                user_input = console.input("[bold green]You:[/bold green] ")
            except EOFError:
                break

            if not user_input.strip():
                continue

            if user_input.strip().lower() in {"exit", "quit", "q"}:
                break

            with console.status("[dim]Thinking...[/dim]", spinner="dots"):
                response, turn_cost = await orchestrator.run(user_input)

            console.print()
            console.print(
                Panel(
                    Text(response),
                    title="[bold blue]Wheat[/bold blue]",
                    border_style="blue",
                    padding=(0, 1),
                )
            )
            console.print(f"[dim]{turn_cost.summary()}[/dim]")
            console.print()

    except KeyboardInterrupt:
        console.print("\n[dim]Goodbye![/dim]")
    finally:
        scheduler_task.cancel()
        scheduler.close()
        memory_store.close()


def main() -> None:
    """Entry point."""
    asyncio.run(run_cli())


if __name__ == "__main__":
    main()
