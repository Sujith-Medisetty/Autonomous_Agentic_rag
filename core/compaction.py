"""
Context compaction — summarize old messages when context gets large.
Ported from Rust: runtime/src/compact.rs

When the session history grows large, Claude's context window fills up.
Compaction summarizes old messages so the session can continue.
"""

from dataclasses import dataclass

from api.types import (
    ConversationMessage,
    MessageRole,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseContentBlock,
)
from core.session import Session


# Ported from Rust: compact.rs constants and preambles
COMPACT_PREAMBLE = (
    "This session is being continued from a previous conversation that ran out of context. "
    "The summary below covers the earlier portion of the conversation.\n\n"
)

COMPACT_RESUME_INSTRUCTION = (
    "Continue the conversation from where it left off without asking the user any further "
    "questions. Resume directly — do not acknowledge the summary, do not recap what was "
    "happening, and do not preface with continuation text."
)

PRESERVE_RECENT_MESSAGES = 4     # keep last N turns intact
MAX_TOKENS_BEFORE_COMPACT = 80_000  # compact at 80k estimated tokens

# chars per token estimate (rough, used for fast estimation)
CHARS_PER_TOKEN = 4


@dataclass
class CompactionConfig:
    """Ported from Rust: compact.rs CompactionConfig"""
    preserve_recent_messages: int = PRESERVE_RECENT_MESSAGES
    max_estimated_tokens:     int = MAX_TOKENS_BEFORE_COMPACT


@dataclass
class CompactionResult:
    """Result of a compaction run."""
    summary:               str
    removed_message_count: int
    new_session:           Session


# ---------------------------------------------------------------------------
# Token estimation
# Ported from Rust: compact.rs estimate_session_tokens()
# ---------------------------------------------------------------------------

def estimate_session_tokens(session: Session) -> int:
    """Rough token count for the full session history."""
    return sum(_estimate_message_tokens(msg) for msg in session.messages)


def _estimate_message_tokens(msg: ConversationMessage) -> int:
    """Estimate tokens for one message. Ported from Rust: estimate_message_tokens()"""
    total = 4  # role overhead
    for block in msg.blocks:
        if isinstance(block, TextBlock):
            total += max(1, len(block.text) // CHARS_PER_TOKEN)
        elif isinstance(block, ThinkingBlock):
            total += max(1, len(block.thinking) // CHARS_PER_TOKEN)
        elif isinstance(block, ToolUseContentBlock):
            total += max(1, len(str(block.input)) // CHARS_PER_TOKEN) + 10
        elif isinstance(block, ToolResultBlock):
            total += max(1, len(block.output) // CHARS_PER_TOKEN) + 5
    return total


# ---------------------------------------------------------------------------
# Should compact check
# Ported from Rust: compact.rs should_compact()
# ---------------------------------------------------------------------------

def should_compact(session: Session, config: CompactionConfig | None = None) -> bool:
    """Return True when the session should be compacted."""
    cfg   = config or CompactionConfig()
    msgs  = session.messages

    # don't compact if too few messages
    if len(msgs) <= cfg.preserve_recent_messages:
        return False

    estimated = estimate_session_tokens(session)
    return estimated >= cfg.max_estimated_tokens


# ---------------------------------------------------------------------------
# Compact a session
# Ported from Rust: compact.rs compact_session()
# ---------------------------------------------------------------------------

def compact_session(
    session:   Session,
    config:    CompactionConfig | None = None,
) -> CompactionResult:
    """
    Summarize old messages, preserve recent ones.
    Returns CompactionResult with new session containing the summary + recent messages.

    Ported from Rust: compact.rs compact_session()
    """
    cfg  = config or CompactionConfig()
    msgs = session.messages

    # split into: messages to summarize | messages to preserve
    preserve_count = min(cfg.preserve_recent_messages, len(msgs))
    to_summarize   = msgs[:-preserve_count] if preserve_count > 0 else msgs
    to_preserve    = msgs[-preserve_count:] if preserve_count > 0 else []

    # build summary from old messages
    summary = _summarize_messages(to_summarize)

    # build the continuation message
    continuation = _build_continuation_message(summary)

    # create new session with summary + preserved messages
    new_session = Session(
        workspace_root = session.workspace_root,
        model          = session.model,
    )
    if session._persistence_path:
        new_session.set_persistence_path(session._persistence_path)

    # inject continuation as first user message
    new_session.messages = [
        ConversationMessage(
            role   = MessageRole.USER,
            blocks = [TextBlock(text=continuation)],
        )
    ] + list(to_preserve)

    new_session.compaction = type("Compaction", (), {
        "count":                 (session.compaction.count + 1) if session.compaction else 1,
        "removed_message_count": len(to_summarize),
        "summary":               summary,
    })()

    return CompactionResult(
        summary               = summary,
        removed_message_count = len(to_summarize),
        new_session           = new_session,
    )


def _build_continuation_message(summary: str) -> str:
    """Build the message that replaces old history. Ported from Rust."""
    return (
        f"{COMPACT_PREAMBLE}"
        f"Summary:\n{summary.strip()}\n\n"
        f"{COMPACT_RESUME_INSTRUCTION}"
    )


# ---------------------------------------------------------------------------
# Summarizer
# Ported from Rust: compact.rs summarize_messages()
# ---------------------------------------------------------------------------

def _summarize_messages(messages: list[ConversationMessage]) -> str:
    """
    Build a text summary of a list of messages.
    Ported from Rust: compact.rs summarize_messages()

    In the Rust version this calls Claude to summarize.
    Here we build a structured text summary without another API call
    to keep things simple. The loop calls this before sending to Claude
    which then sees the continuation message.
    """
    lines = []
    files_mentioned: set[str] = set()
    tools_used:      list[str] = []

    for msg in messages:
        role = msg.role.value

        for block in msg.blocks:
            if isinstance(block, TextBlock) and block.text.strip():
                preview = block.text.strip()[:300]
                lines.append(f"[{role}]: {preview}")

            elif isinstance(block, ToolUseContentBlock):
                tool_info = f"{block.name}"
                inp = block.input
                if "command" in inp:
                    tool_info += f"({str(inp['command'])[:80]})"
                elif "path" in inp:
                    tool_info += f"({inp['path']})"
                    files_mentioned.add(inp["path"])
                elif "pattern" in inp:
                    tool_info += f"({inp['pattern']})"
                tools_used.append(tool_info)

            elif isinstance(block, ToolResultBlock):
                if not block.is_error:
                    preview = block.output.strip()[:200]
                    lines.append(f"[tool result from {block.tool_name}]: {preview}")

    # build structured summary
    parts = []

    if lines:
        parts.append("Conversation history:")
        parts.extend(f"  {line}" for line in lines[:20])

    if tools_used:
        parts.append(f"\nTools used: {', '.join(tools_used[:10])}")

    if files_mentioned:
        parts.append(f"\nFiles referenced: {', '.join(sorted(files_mentioned)[:10])}")

    return "\n".join(parts) if parts else "Previous conversation (no significant content found)."
