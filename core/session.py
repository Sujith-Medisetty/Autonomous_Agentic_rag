"""
Session — conversation history, persistence, resume.
Ported from Rust: runtime/src/session.rs

Stores all messages in memory and persists to JSONL file after each turn.
Sessions can be resumed by loading a JSONL file.
"""

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from api.types import (
    ContentBlock,
    ConversationMessage,
    MessageRole,
    TextBlock,
    ThinkingBlock,
    TokenUsage,
    ToolResultBlock,
    ToolUseContentBlock,
)

# Ported from Rust: session.rs constants
SESSION_VERSION         = 1
ROTATE_AFTER_BYTES      = 256 * 1024   # rotate JSONL file at 256KB
MAX_JSONL_FIELD_CHARS   = 16 * 1024    # truncate large fields in JSONL


@dataclass
class SessionCompaction:
    """Metadata about a compaction that summarized old messages."""
    count: int
    removed_message_count: int
    summary: str


@dataclass
class Session:
    """
    Full conversation state.
    Ported from Rust: runtime/src/session.rs Session struct.

    Core field is messages — the full history sent to the model every turn.
    """
    session_id: str                              = field(default_factory=lambda: str(uuid.uuid4()))
    version: int                                 = SESSION_VERSION
    created_at_ms: int                           = field(default_factory=lambda: int(time.time() * 1000))
    updated_at_ms: int                           = field(default_factory=lambda: int(time.time() * 1000))
    messages: list[ConversationMessage]          = field(default_factory=list)
    compaction: SessionCompaction | None         = None
    workspace_root: str | None                   = None
    model: str | None                            = None
    _persistence_path: Path | None               = field(default=None, repr=False)

    # -----------------------------------------------------------------------
    # Message management
    # -----------------------------------------------------------------------

    def push_user_text(self, text: str) -> None:
        """Add a user text message to history."""
        msg = ConversationMessage(
            role   = MessageRole.USER,
            blocks = [TextBlock(text=text)],
        )
        self._push(msg)

    def push_assistant_response(
        self,
        text: str,
        thinking: str,
        tool_calls: list,
        usage: TokenUsage | None = None,
    ) -> None:
        """Add the assistant's response to history."""
        blocks: list[ContentBlock] = []

        if thinking:
            blocks.append(ThinkingBlock(thinking=thinking))

        if text:
            blocks.append(TextBlock(text=text))

        for tc in tool_calls:
            blocks.append(ToolUseContentBlock(
                id    = tc.id,
                name  = tc.name,
                input = tc.input,
            ))

        msg = ConversationMessage(
            role   = MessageRole.ASSISTANT,
            blocks = blocks,
            usage  = usage,
        )
        self._push(msg)

    def push_tool_result(
        self,
        tool_use_id: str,
        tool_name: str,
        output: str,
        is_error: bool = False,
    ) -> None:
        """Add a tool result to history."""
        msg = ConversationMessage(
            role   = MessageRole.TOOL,
            blocks = [ToolResultBlock(
                tool_use_id = tool_use_id,
                tool_name   = tool_name,
                output      = output,
                is_error    = is_error,
            )],
        )
        self._push(msg)

    def _push(self, msg: ConversationMessage) -> None:
        self.updated_at_ms = int(time.time() * 1000)
        self.messages.append(msg)
        self._persist_message(msg)

    # -----------------------------------------------------------------------
    # Persistence (JSONL)
    # Ported from Rust: session.rs SessionPersistence
    # -----------------------------------------------------------------------

    def set_persistence_path(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._persistence_path = path

    def _persist_message(self, msg: ConversationMessage) -> None:
        if not self._persistence_path:
            return

        entry = self._serialize_message(msg)
        line  = json.dumps(entry, ensure_ascii=False)

        # truncate very large fields (same as Rust JSONL_TRUNCATION_MARKER logic)
        if len(line) > MAX_JSONL_FIELD_CHARS * 4:
            line = json.dumps({"truncated": True, "role": msg.role.value})

        with open(self._persistence_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        self._maybe_rotate()

    def _maybe_rotate(self) -> None:
        """Rotate JSONL file if it exceeds size limit. Ported from Rust."""
        if not self._persistence_path:
            return
        if not self._persistence_path.exists():
            return
        if self._persistence_path.stat().st_size < ROTATE_AFTER_BYTES:
            return

        # rename current → .1, old .1 → .2, etc. (keep max 3)
        for i in range(2, 0, -1):
            src = self._persistence_path.with_suffix(f".{i}")
            dst = self._persistence_path.with_suffix(f".{i + 1}")
            if src.exists():
                src.rename(dst)

        self._persistence_path.rename(
            self._persistence_path.with_suffix(".1")
        )

    # -----------------------------------------------------------------------
    # Serialization helpers
    # -----------------------------------------------------------------------

    def _serialize_message(self, msg: ConversationMessage) -> dict:
        blocks = []
        for b in msg.blocks:
            if isinstance(b, TextBlock):
                blocks.append({"type": "text", "text": b.text})
            elif isinstance(b, ThinkingBlock):
                d = {"type": "thinking", "thinking": b.thinking}
                if b.signature:
                    d["signature"] = b.signature
                blocks.append(d)
            elif isinstance(b, ToolUseContentBlock):
                blocks.append({
                    "type":  "tool_use",
                    "id":    b.id,
                    "name":  b.name,
                    "input": b.input,
                })
            elif isinstance(b, ToolResultBlock):
                blocks.append({
                    "type":        "tool_result",
                    "tool_use_id": b.tool_use_id,
                    "tool_name":   b.tool_name,
                    "output":      b.output,
                    "is_error":    b.is_error,
                })
        entry: dict = {
            "role":   msg.role.value,
            "blocks": blocks,
        }
        if msg.usage:
            entry["usage"] = {
                "input_tokens":           msg.usage.input_tokens,
                "output_tokens":          msg.usage.output_tokens,
                "cache_creation_tokens":  msg.usage.cache_creation_tokens,
                "cache_read_tokens":      msg.usage.cache_read_tokens,
            }
        return entry

    # -----------------------------------------------------------------------
    # Load / Resume
    # -----------------------------------------------------------------------

    @classmethod
    def load(cls, path: Path) -> "Session":
        """
        Load a session from a JSONL file for resume.
        Ported from Rust: session.rs Session::load()
        """
        session = cls()
        session._persistence_path = path

        if not path.exists():
            raise FileNotFoundError(f"Session file not found: {path}")

        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    msg   = cls._deserialize_message(entry)
                    if msg:
                        session.messages.append(msg)
                except (json.JSONDecodeError, KeyError):
                    continue

        return session

    @classmethod
    def _deserialize_message(cls, entry: dict) -> ConversationMessage | None:
        role_str = entry.get("role")
        try:
            role = MessageRole(role_str)
        except ValueError:
            return None

        blocks: list[ContentBlock] = []
        for b in entry.get("blocks", []):
            btype = b.get("type")
            if btype == "text":
                blocks.append(TextBlock(text=b["text"]))
            elif btype == "thinking":
                blocks.append(ThinkingBlock(
                    thinking  = b["thinking"],
                    signature = b.get("signature"),
                ))
            elif btype == "tool_use":
                blocks.append(ToolUseContentBlock(
                    id    = b["id"],
                    name  = b["name"],
                    input = b.get("input", {}),
                ))
            elif btype == "tool_result":
                blocks.append(ToolResultBlock(
                    tool_use_id = b["tool_use_id"],
                    tool_name   = b.get("tool_name", ""),
                    output      = b.get("output", ""),
                    is_error    = b.get("is_error", False),
                ))

        usage = None
        if "usage" in entry:
            u     = entry["usage"]
            usage = TokenUsage(
                input_tokens          = u.get("input_tokens", 0),
                output_tokens         = u.get("output_tokens", 0),
                cache_creation_tokens = u.get("cache_creation_tokens", 0),
                cache_read_tokens     = u.get("cache_read_tokens", 0),
            )

        return ConversationMessage(role=role, blocks=blocks, usage=usage)
