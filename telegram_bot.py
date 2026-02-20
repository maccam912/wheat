"""Telegram bot entrypoint for the token-miserly agent."""

import asyncio
import contextlib
import os
import sys

import logfire
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from wheat.memory_store import MemoryStore
from wheat.message_sender import TelegramMessageSender
from wheat.orchestrator import Orchestrator
from wheat.scheduler import Scheduler
from wheat.tool_registry import ToolRegistry
from wheat.tools import register_builtin_tools

load_dotenv()

# ── Logfire tracing ──────────────────────────────────────────────
logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()

# Global orchestrator and memory store
memory_store: MemoryStore | None = None
orchestrator: Orchestrator | None = None
scheduler: Scheduler | None = None
sender: TelegramMessageSender | None = None
scheduler_task: asyncio.Task[None] | None = None


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send a message when the command /start is issued."""
    if update.message is None:
        return
    await update.message.reply_text(
        "Hi! I am Wheat, your token-miserly AI assistant. How can I help you today?"
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming messages and pass them to the Orchestrator."""
    if update.message is None or update.message.text is None:
        return

    user_input = update.message.text
    if sender is None or orchestrator is None:
        await update.message.reply_text("Bot is still initializing. Please try again in a moment.")
        return

    # Capture chat_id for proactive messaging
    sender.set_chat_id(update.message.chat_id)

    # Send a "typing..." action
    await update.message.chat.send_action(action="typing")

    try:
        response, turn_cost = await orchestrator.run(user_input)
        await update.message.reply_text(response)
    except Exception as e:
        logfire.error("Error generating response", error=str(e))
        await update.message.reply_text("Sorry, I encountered an error while processing your request.")


async def post_init(application: Application) -> None:
    """Initialize orchestrator components on startup."""
    global memory_store, orchestrator, scheduler, sender, scheduler_task
    memory_store = MemoryStore(db_path="memories.db")
    sender = TelegramMessageSender(application.bot)
    scheduler = Scheduler(db_path="memories.db")
    tool_registry = ToolRegistry()
    register_builtin_tools(tool_registry, memory_store, scheduler=scheduler, sender=sender)
    orchestrator = Orchestrator(
        memory_store=memory_store, tool_registry=tool_registry
    )
    scheduler.set_orchestrator(orchestrator)
    scheduler.set_sender(sender)
    scheduler_task = asyncio.create_task(scheduler.start())


async def post_shutdown(application: Application) -> None:
    """Cleanup orchestrator components on shutdown."""
    global memory_store, scheduler, scheduler_task
    if scheduler_task and not scheduler_task.done():
        scheduler_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await scheduler_task
        scheduler_task = None
    if scheduler:
        scheduler.close()
        scheduler = None
    if memory_store:
        memory_store.close()
        memory_store = None


def main() -> None:
    """Start the bot."""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        print("Please set TELEGRAM_BOT_TOKEN in your .env file.")
        sys.exit(1)

    # Create the Application and pass it your bot's token.
    # We initialize the dependencies in post_init so they run in the async event loop.
    application = (
        Application.builder()
        .token(token)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    # on different commands - answer in Telegram
    application.add_handler(CommandHandler("start", start_command))

    # on non command i.e message - text
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("Starting Telegram bot... Press Ctrl+C to stop.")
    
    # Run the bot until the user presses Ctrl-C
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
