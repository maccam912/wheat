"""Message delivery abstraction for CLI and Telegram modes.

Provides a unified interface so tools (send_message, scheduler)
can deliver messages to the human regardless of which entrypoint
is running.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from rich.console import Console
    from telegram import Bot

logger = logging.getLogger(__name__)


@runtime_checkable
class MessageSender(Protocol):
    """Protocol for delivering messages to the human."""

    async def send_to_human(self, text: str) -> bool: ...


class CliMessageSender:
    """Delivers messages by printing to the Rich console."""

    def __init__(self, console: Console) -> None:
        self._console = console

    async def send_to_human(self, text: str) -> bool:
        from rich.panel import Panel
        from rich.text import Text

        try:
            self._console.print()
            self._console.print(
                Panel(
                    Text(text),
                    title="[bold magenta]Wheat (scheduled)[/bold magenta]",
                    border_style="magenta",
                    padding=(0, 1),
                )
            )
            return True
        except Exception as e:
            logger.error("CLI send failed: %s", e)
            return False


class TelegramMessageSender:
    """Delivers messages via Telegram bot API."""

    def __init__(self, bot: Bot) -> None:
        self._bot = bot
        self._chat_id: int | None = None

    def set_chat_id(self, chat_id: int) -> None:
        """Capture the chat ID from an incoming message."""
        self._chat_id = chat_id

    async def send_to_human(self, text: str) -> bool:
        if self._chat_id is None:
            logger.warning("TelegramMessageSender: no chat_id set, cannot send")
            return False
        try:
            await self._bot.send_message(chat_id=self._chat_id, text=text)
            return True
        except Exception as e:
            logger.error("Telegram send failed: %s", e)
            return False
