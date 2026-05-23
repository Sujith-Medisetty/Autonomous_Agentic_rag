"""
Data types for the API layer.
Ported from Rust: api/src/types.rs

Covers all stream event types, content blocks, tool definitions,
token usage — everything that flows between the model and the loop.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Stream event types (from Rust's ContentBlockDelta enum)
# ---------------------------------------------------------------------------

class DeltaType(Enum):
    TEXT       = "text_delta"
    INPUT_JSON = "input_json_delta"
    THINKING   = "thinking_delta"
    SIGNATURE  = "signature_delta"


@dataclass
class TextDelta:
    text: str


@dataclass
class ThinkingDelta:
    """Claude native thinking or extracted <thinking> tag content."""
    thinking: str


@dataclass
class InputJsonDelta:
    """Partial JSON for a tool call input, arrives in chunks."""
    partial_json: str


@dataclass
class ToolUseBlock:
    """A fully assembled tool call after stream ends."""
    id: str
    name: str
    input: dict


@dataclass
class TokenUsage:
    """
    Token usage tracked per API call.
    Ported from Rust: runtime/src/usage.rs
    """
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0   # tokens written to Anthropic cache
    cache_read_tokens: int = 0       # tokens read from Anthropic cache (cheaper)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def billed_input(self) -> int:
        """Cache reads are billed at 10% so track separately."""
        return self.input_tokens + self.cache_creation_tokens


# ---------------------------------------------------------------------------
# Content block types (from Rust's ContentBlock enum in session.rs)
# ---------------------------------------------------------------------------

class MessageRole(Enum):
    SYSTEM    = "system"
    USER      = "user"
    ASSISTANT = "assistant"
    TOOL      = "tool"


@dataclass
class TextBlock:
    text: str


@dataclass
class ThinkingBlock:
    thinking: str
    signature: str | None = None


@dataclass
class ToolUseContentBlock:
    id: str
    name: str
    input: dict


@dataclass
class ToolResultBlock:
    tool_use_id: str
    tool_name: str
    output: str
    is_error: bool = False


# A single piece of content inside a message
ContentBlock = TextBlock | ThinkingBlock | ToolUseContentBlock | ToolResultBlock


@dataclass
class ConversationMessage:
    """
    One full message in the conversation history.
    Ported from Rust: runtime/src/session.rs ConversationMessage
    """
    role: MessageRole
    blocks: list[ContentBlock] = field(default_factory=list)
    usage: TokenUsage | None = None


# ---------------------------------------------------------------------------
# API request/response (from Rust: api/src/types.rs MessageRequest)
# ---------------------------------------------------------------------------

@dataclass
class ToolDefinition:
    """What we send to the model to describe an available tool."""
    name: str
    description: str
    input_schema: dict


@dataclass
class ApiRequest:
    """
    Fully assembled request sent to the model on each loop iteration.
    Ported from Rust: runtime/src/conversation.rs ApiRequest
    """
    system_prompt: str
    messages: list[ConversationMessage]
    tools: list[ToolDefinition] = field(default_factory=list)
    thinking_config: dict | None = None      # for Claude native thinking
    cache_control: bool = True               # whether to inject cache_control


# ---------------------------------------------------------------------------
# Assembled response after stream ends
# ---------------------------------------------------------------------------

@dataclass
class AssistantResponse:
    """
    Complete assembled response from one model turn.
    Built by stream_processor.py after all stream events arrive.
    """
    text: str
    thinking: str
    tool_calls: list[ToolUseBlock] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
