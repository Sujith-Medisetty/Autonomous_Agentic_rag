"""
Stream processor — assembles raw SSE events into a clean AssistantResponse.
Ported from Rust: api/src/types.rs + runtime/src/conversation.rs build_assistant_message()

Handles both Anthropic format and OpenAI format streams.
Accumulates text, thinking, and tool call JSON across chunks.
"""

import json

from .types import (
    AssistantResponse,
    TextDelta,
    ThinkingDelta,
    TokenUsage,
    ToolUseBlock,
)
from .thinking import ThinkingProtocol


class StreamProcessor:
    """
    Stateful processor for one model turn's stream.

    Feed it raw event dicts from SSEParser.
    Call finalize() when stream ends to get AssistantResponse.

    Rust equivalent: build_assistant_message() in conversation.rs
    """

    def __init__(self, provider: str, thinking: ThinkingProtocol | None = None):
        self.provider  = provider
        self.thinking  = thinking or ThinkingProtocol(enabled=False)

        # accumulators
        self._text_buffer     = ""
        self._thinking_buffer = ""
        self._tool_calls: dict[int, dict] = {}  # index → {id, name, json}
        self._usage           = TokenUsage()

        # live delta callbacks (optional, for streaming display)
        self.on_text_delta     = None
        self.on_thinking_delta = None

    def process(self, events: list[dict]) -> None:
        """Process a batch of raw SSE event dicts."""
        for event in events:
            if self.provider == "anthropic":
                self._process_anthropic(event)
            else:
                self._process_openai(event)

    def _process_anthropic(self, event: dict) -> None:
        """
        Handle Anthropic-format stream events.
        Event types from Rust: types.rs StreamEvent enum.
        """
        etype = event.get("type")

        if etype == "message_start":
            usage = event.get("message", {}).get("usage", {})
            self._usage.input_tokens          = usage.get("input_tokens", 0)
            self._usage.cache_creation_tokens = usage.get("cache_creation_input_tokens", 0)
            self._usage.cache_read_tokens     = usage.get("cache_read_input_tokens", 0)

        elif etype == "content_block_start":
            block = event.get("content_block", {})
            if block.get("type") == "tool_use":
                index = event.get("index", 0)
                self._tool_calls[index] = {
                    "id":   block.get("id", ""),
                    "name": block.get("name", ""),
                    "json": "",
                }

        elif etype == "content_block_delta":
            delta = event.get("delta", {})
            dtype = delta.get("type")

            if dtype == "text_delta":
                text = delta.get("text", "")
                self._text_buffer += text
                if self.on_text_delta:
                    self.on_text_delta(text)

            elif dtype == "thinking_delta":
                # Claude native thinking
                thinking = delta.get("thinking", "")
                self._thinking_buffer += thinking
                if self.on_thinking_delta:
                    self.on_thinking_delta(thinking)

            elif dtype == "input_json_delta":
                # tool call JSON arriving in chunks
                index   = event.get("index", 0)
                partial = delta.get("partial_json", "")
                if index in self._tool_calls:
                    self._tool_calls[index]["json"] += partial

        elif etype == "message_delta":
            usage = event.get("usage", {})
            self._usage.output_tokens = usage.get("output_tokens", 0)

    def _process_openai(self, event: dict) -> None:
        """
        Handle OpenAI-format stream events.
        Works for Ollama, Groq, GPT, Mistral, DeepSeek, xAI — all OpenAI compat.
        """
        choices = event.get("choices", [])
        if not choices:
            # usage-only event (some providers send this at end)
            usage = event.get("usage")
            if usage:
                self._usage.input_tokens  = usage.get("prompt_tokens", 0)
                self._usage.output_tokens = usage.get("completion_tokens", 0)
            return

        choice = choices[0]
        delta  = choice.get("delta", {})

        # text content
        content = delta.get("content")
        if content:
            self._text_buffer += content
            if self.on_text_delta:
                self.on_text_delta(content)

        # tool calls (arrive in chunks with index)
        tool_calls = delta.get("tool_calls", [])
        for tc in tool_calls:
            idx = tc.get("index", 0)
            if idx not in self._tool_calls:
                self._tool_calls[idx] = {
                    "id":   tc.get("id", ""),
                    "name": tc.get("function", {}).get("name", ""),
                    "json": "",
                }
            # id and name may arrive in later chunks too
            if tc.get("id"):
                self._tool_calls[idx]["id"] = tc["id"]
            fn   = tc.get("function", {})
            name = fn.get("name")
            args = fn.get("arguments", "")
            if name:
                self._tool_calls[idx]["name"] = name
            self._tool_calls[idx]["json"] += args

        # usage (OpenAI sends this in final chunk)
        usage = event.get("usage")
        if usage:
            self._usage.input_tokens  = usage.get("prompt_tokens", 0)
            self._usage.output_tokens = usage.get("completion_tokens", 0)

    def finalize(self) -> AssistantResponse:
        """
        Call after the stream ends.
        Returns fully assembled AssistantResponse.

        For non-Anthropic providers: extract <thinking> tags from text.
        Rust equivalent: end of build_assistant_message() in conversation.rs
        """
        text     = self._text_buffer
        thinking = self._thinking_buffer

        # for non-Claude models: extract <thinking> tags from text output
        if self.provider != "anthropic" and self.thinking.enabled:
            thinking, text = self.thinking.parse_response(text, self.provider)

        # assemble tool calls — parse accumulated JSON
        tool_calls = []
        for tc in self._tool_calls.values():
            if not tc.get("name"):
                continue
            try:
                input_data = json.loads(tc["json"]) if tc["json"] else {}
            except json.JSONDecodeError:
                input_data = {"raw": tc["json"]}

            tool_calls.append(ToolUseBlock(
                id    = tc["id"],
                name  = tc["name"],
                input = input_data,
            ))

        return AssistantResponse(
            text       = text,
            thinking   = thinking,
            tool_calls = tool_calls,
            usage      = self._usage,
        )
