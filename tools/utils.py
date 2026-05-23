"""
Utility tools — TodoWrite, Sleep, AskUserQuestion,
SendUserMessage, ToolSearch.

Ported from Rust: tools/src/lib.rs corresponding tool specs.
"""

import time
import json
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# TodoWrite — task tracking during long sessions
# Ported from Rust: tools/src/lib.rs TodoWrite
# ---------------------------------------------------------------------------

TODO_FILE = Path.home() / ".agent" / "todos.json"


def todo_write(todos: list[dict]) -> str:
    """
    Write/update the todo list for the current session.
    Each todo: {id, content, status: pending|in_progress|completed, priority: high|medium|low}
    Ported from Rust: tools/src/lib.rs TodoWrite
    """
    TODO_FILE.parent.mkdir(parents=True, exist_ok=True)

    validated = []
    for todo in todos:
        validated.append({
            "id":       todo.get("id", str(len(validated) + 1)),
            "content":  todo.get("content", ""),
            "status":   todo.get("status", "pending"),
            "priority": todo.get("priority", "medium"),
        })

    TODO_FILE.write_text(json.dumps(validated, indent=2), encoding="utf-8")

    lines   = ["Updated todo list:"]
    icons   = {"completed": "✅", "in_progress": "🔄", "pending": "⬜"}
    for t in validated:
        icon = icons.get(t["status"], "⬜")
        lines.append(f"  {icon} [{t['priority']}] {t['content']}")

    return "\n".join(lines)


def todo_read() -> str:
    """Read current todo list."""
    if not TODO_FILE.exists():
        return "No todos yet."

    todos = json.loads(TODO_FILE.read_text(encoding="utf-8"))
    if not todos:
        return "Todo list is empty."

    icons = {"completed": "✅", "in_progress": "🔄", "pending": "⬜"}
    lines = ["Current todos:"]
    for t in todos:
        icon = icons.get(t["status"], "⬜")
        lines.append(f"  {icon} [{t['priority']}] {t['content']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sleep — wait for a duration
# Ported from Rust: tools/src/lib.rs Sleep
# ---------------------------------------------------------------------------

def sleep_tool(seconds: float) -> str:
    """
    Wait for N seconds. Used to wait for background processes.
    Ported from Rust: tools/src/lib.rs Sleep
    """
    if seconds > 300:
        return "Sleep duration capped at 300 seconds."
    time.sleep(seconds)
    return f"Slept for {seconds} seconds."


# ---------------------------------------------------------------------------
# AskUserQuestion — Claude asks the user a question and waits for answer
# Ported from Rust: tools/src/lib.rs AskUserQuestion
# ---------------------------------------------------------------------------

def ask_user_question(question: str) -> str:
    """
    Ask the user a question and return their answer.
    Blocks until user responds.
    Ported from Rust: tools/src/lib.rs AskUserQuestion
    """
    print(f"\n\033[33m❓ {question}\033[0m")
    try:
        answer = input("  Your answer: ").strip()
        return answer if answer else "(no answer provided)"
    except (KeyboardInterrupt, EOFError):
        return "(user cancelled)"


# ---------------------------------------------------------------------------
# SendUserMessage — Claude sends a message/update to the user
# Ported from Rust: tools/src/lib.rs SendUserMessage
# ---------------------------------------------------------------------------

def send_user_message(message: str) -> str:
    """
    Send a message to the user (status update, notification, result).
    In interactive mode: prints to terminal.
    In auto/Slack mode: sends to Slack thread (handled by caller).
    Ported from Rust: tools/src/lib.rs SendUserMessage
    """
    print(f"\n\033[32m💬 {message}\033[0m")
    return "Message sent."


# ---------------------------------------------------------------------------
# ToolSearch — Claude discovers available tools by keyword
# Ported from Rust: tools/src/lib.rs ToolSearch
# ---------------------------------------------------------------------------

def tool_search(query: str, tool_registry) -> str:
    """
    Search available tools by name or description keyword.
    Helps Claude discover what tools exist.
    Ported from Rust: tools/src/lib.rs ToolSearch
    """
    query_lower = query.lower()
    results     = []

    for tool_def in tool_registry.definitions():
        if (query_lower in tool_def.name.lower() or
                query_lower in (tool_def.description or "").lower()):
            results.append(f"  {tool_def.name}: {tool_def.description[:100]}")

    if not results:
        return f"No tools found matching '{query}'"

    lines = [f"Tools matching '{query}':"] + results
    return "\n".join(lines)
