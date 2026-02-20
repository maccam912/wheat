"""Built-in tools for the token-miserly agent.

All tools are async callables that accept a single string input
and return a string result. Tools marked needs_llm=False are
called directly during step execution (0 LLM tokens).
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import TYPE_CHECKING
from datetime import datetime, timezone

import httpx

if TYPE_CHECKING:
    from wheat.memory_store import MemoryStore
    from wheat.tool_registry import ToolRegistry


# ---------------------------------------------------------------------------
# Calculator (needs_llm=False)
# ---------------------------------------------------------------------------

# Safe operators for math evaluation
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pi": math.pi,
    "e": math.e,
}


def _safe_eval_node(node: ast.AST) -> float:
    """Recursively evaluate an AST node with only safe operations."""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
        val = _SAFE_FUNCS[node.id]
        if isinstance(val, (int, float)):
            return float(val)
        raise ValueError(f"'{node.id}' is a function, not a constant")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        return _SAFE_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            func = _SAFE_FUNCS[node.func.id]
            if callable(func):
                args = [_safe_eval_node(a) for a in node.args]
                return float(func(*args))
        raise ValueError(f"Unsupported function: {ast.dump(node.func)}")
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


async def calculator(expr: str) -> str:
    """Safely evaluate a math expression. No code execution risk.

    Supports: +, -, *, /, //, %, **, abs, round, min, max,
    sqrt, log, log10, sin, cos, tan, pi, e
    """
    # Strip any natural language wrapping — extract the math part
    # Try to find something that looks like a math expression
    cleaned = expr.strip()
    # Remove common prefixes the LLM might add
    for prefix in ("calculate ", "compute ", "evaluate ", "what is ", "result of "):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix):]

    try:
        tree = ast.parse(cleaned.strip(), mode="eval")
        result = _safe_eval_node(tree)
        # Clean up float display
        if result == int(result):
            return str(int(result))
        return f"{result:.10g}"
    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# Date/Time (needs_llm=False)
# ---------------------------------------------------------------------------


async def current_datetime(query: str) -> str:
    """Return the current date and time in UTC."""
    now = datetime.now(timezone.utc)
    return now.strftime("%A, %B %d, %Y at %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Web Search via SearXNG (needs_llm=True)
# ---------------------------------------------------------------------------

_SEARXNG_URL = "http://searxng.k3s.koski.co"


async def web_search(query: str) -> str:
    """Search the web using a self-hosted SearXNG instance.

    Returns top 5 results. The step executor LLM interprets them.
    """
    cleaned = query.strip()
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{_SEARXNG_URL}/search",
                params={"q": cleaned, "format": "json", "categories": "general"},
            )
            resp.raise_for_status()
            data = resp.json()

        results = data.get("results", [])[:5]
        if not results:
            return "No results found."

        parts = []
        for r in results:
            title = r.get("title", "")
            content = r.get("content", "")
            url = r.get("url", "")
            parts.append(f"- {title}: {content} ({url})")
        return "\n".join(parts)[:2000]
    except Exception as e:
        return f"Search error: {e}"


# ---------------------------------------------------------------------------
# Web Fetch (needs_llm=True — LLM extracts the answer from page content)
# ---------------------------------------------------------------------------


async def web_fetch(url: str) -> str:
    """Fetch a URL and return the text content (truncated to 2000 chars).

    The step executor LLM will interpret the content.
    """
    cleaned = url.strip().strip("\"'")
    try:
        async with httpx.AsyncClient(
            follow_redirects=True, timeout=10.0
        ) as client:
            resp = await client.get(cleaned)
            resp.raise_for_status()
            text = resp.text
            # Strip HTML tags for a rough text extraction
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            return text[:2000]
    except Exception as e:
        return f"Fetch error: {e}"


# ---------------------------------------------------------------------------
# Registry builder
# ---------------------------------------------------------------------------


def register_builtin_tools(registry: "ToolRegistry", memory_store: "MemoryStore | None" = None) -> None:
    """Register all built-in tools with the given registry."""
    from wheat.tool_registry import ToolRegistry  # avoid circular

    if memory_store is not None:
        async def add_essential_note(content: str) -> str:
            """Add a short essential note (max 10) to the agent's system prompt. Returns the ID."""
            try:
                note_id = memory_store.add_essential_note(content.strip())
                return f"Successfully added essential note. ID: {note_id}"
            except Exception as e:
                return str(e)

        async def remove_essential_note(note_id: str) -> str:
            """Remove an essential note from the system prompt by its short ID."""
            try:
                removed = memory_store.remove_essential_note(note_id.strip())
                if removed:
                    return f"Successfully removed note {note_id}."
                return f"Note {note_id} not found."
            except Exception as e:
                return str(e)
                
        registry.register(
            name="add_essential_note",
            description="Add an essential note to the system prompt (max 10).",
            function=add_essential_note,
            needs_llm=True,
        )
        registry.register(
            name="remove_essential_note",
            description="Remove an essential note from the system prompt by ID.",
            function=remove_essential_note,
            needs_llm=True,
        )

    registry.register(
        name="calculator",
        description="Evaluate math expressions safely",
        function=calculator,
        needs_llm=False,
    )
    registry.register(
        name="datetime",
        description="Get current date and time (UTC)",
        function=current_datetime,
        needs_llm=False,
    )
    registry.register(
        name="web_search",
        description="Search web via SearXNG, returns top results",
        function=web_search,
        needs_llm=True,
    )
    registry.register(
        name="web_fetch",
        description="Fetch URL content, returns text",
        function=web_fetch,
        needs_llm=True,
    )
