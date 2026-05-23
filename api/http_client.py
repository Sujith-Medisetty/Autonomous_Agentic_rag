"""
Raw HTTP client for all LLM providers.
No SDK. Uses requests directly.

Ported from Rust: api/src/providers/anthropic.rs + openai_compat.rs
Our addition: unified client — one class handles all providers.
"""

import json
import requests

from .providers import PROVIDERS, get_api_key
from .sse_parser import SSEParser
from .stream_processor import StreamProcessor
from .types import (
    ApiRequest,
    AssistantResponse,
    ConversationMessage,
    MessageRole,
    TextBlock,
    ThinkingBlock,
    ToolUseContentBlock,
    ToolResultBlock,
)
from .thinking import ThinkingProtocol


class HTTPClient:
    """
    Raw HTTP streaming client for any LLM provider.

    Handles:
    - Building the correct request format (Anthropic vs OpenAI)
    - Streaming SSE response
    - Assembling stream into AssistantResponse

    Rust equivalents:
    - api/src/providers/anthropic.rs AnthropicClient
    - api/src/providers/openai_compat.rs OpenAiCompatClient
    """

    def __init__(
        self,
        provider: str,
        model: str,
        thinking: ThinkingProtocol | None = None,
        timeout: float = 300.0,
    ):
        self.provider = provider
        self.model    = model
        self.thinking = thinking or ThinkingProtocol(enabled=False)
        self.timeout  = timeout

        config       = PROVIDERS[provider]
        self.format  = config["format"]           # "anthropic" or "openai"
        self.base_url = config["base_url"]
        self.endpoint = config["endpoint"]
        self.api_key  = get_api_key(provider)

    def stream(
        self,
        request: ApiRequest,
        on_text = None,
        on_thinking = None,
    ) -> AssistantResponse:
        """
        Send request to model and stream the response.
        Returns fully assembled AssistantResponse.

        on_text: called with each text chunk as it arrives (for live display)
        on_thinking: called with each thinking chunk as it arrives

        Rust equivalent: ApiClient::stream() in conversation.rs
        """
        system, messages, thinking_config = self.thinking.prepare_request(
            self.provider,
            request.system_prompt,
            request.messages,
        )

        if self.format == "anthropic":
            body = self._build_anthropic_body(
                system, messages, request, thinking_config
            )
        else:
            body = self._build_openai_body(system, messages, request)

        processor = StreamProcessor(self.provider, self.thinking)
        processor.on_text_delta     = on_text
        processor.on_thinking_delta = on_thinking

        headers = self._headers()
        url     = f"{self.base_url}{self.endpoint}"

        response = requests.post(
            url,
            headers  = headers,
            json     = body,
            stream   = True,
            timeout  = self.timeout,
        )
        response.raise_for_status()

        parser = SSEParser()
        for chunk in response.iter_content(chunk_size=None):
            if chunk:
                events = parser.push(chunk)
                processor.process(events)

        # flush any remaining buffered data
        remaining = parser.finish()
        processor.process(remaining)

        return processor.finalize()

    # -----------------------------------------------------------------------
    # Request builders
    # -----------------------------------------------------------------------

    def _build_anthropic_body(
        self,
        system: str,
        messages: list[ConversationMessage],
        request: ApiRequest,
        thinking_config: dict | None,
    ) -> dict:
        """Build Anthropic-format request body."""
        body: dict = {
            "model":      self.model,
            "max_tokens": 8096,
            "system":     system,
            "messages":   self._serialize_messages_anthropic(messages),
            "tools":      [
                {
                    "name":         t.name,
                    "description":  t.description,
                    "input_schema": t.input_schema,
                }
                for t in request.tools
            ],
            "stream": True,
        }

        if thinking_config:
            body["thinking"] = thinking_config

        if request.cache_control and messages:
            body = self._inject_cache_controls(body)

        return body

    def _build_openai_body(
        self,
        system: str,
        messages: list[ConversationMessage],
        request: ApiRequest,
    ) -> dict:
        """Build OpenAI-format request body (works for Ollama, Groq, GPT etc)."""
        oai_messages = [{"role": "system", "content": system}]
        oai_messages += self._serialize_messages_openai(messages)

        body: dict = {
            "model":    self.model,
            "messages": oai_messages,
            "stream":   True,
        }

        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name":        t.name,
                        "description": t.description,
                        "parameters":  t.input_schema,
                    },
                }
                for t in request.tools
            ]
            body["tool_choice"] = "auto"

        return body

    # -----------------------------------------------------------------------
    # Message serializers
    # -----------------------------------------------------------------------

    def _serialize_messages_anthropic(
        self, messages: list[ConversationMessage]
    ) -> list[dict]:
        """
        Convert ConversationMessage list to Anthropic API format.
        Ported from Rust: session.rs message serialization logic.
        """
        result = []
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                continue  # system goes in top-level "system" field for Anthropic

            blocks = []
            for block in msg.blocks:
                if isinstance(block, TextBlock):
                    blocks.append({"type": "text", "text": block.text})

                elif isinstance(block, ThinkingBlock):
                    b = {"type": "thinking", "thinking": block.thinking}
                    if block.signature:
                        b["signature"] = block.signature
                    blocks.append(b)

                elif isinstance(block, ToolUseContentBlock):
                    blocks.append({
                        "type":  "tool_use",
                        "id":    block.id,
                        "name":  block.name,
                        "input": block.input,
                    })

                elif isinstance(block, ToolResultBlock):
                    blocks.append({
                        "type":        "tool_result",
                        "tool_use_id": block.tool_use_id,
                        "content":     block.output,
                        "is_error":    block.is_error,
                    })

            role = "user" if msg.role in (
                MessageRole.USER, MessageRole.TOOL
            ) else "assistant"

            result.append({"role": role, "content": blocks})

        return result

    def _serialize_messages_openai(
        self, messages: list[ConversationMessage]
    ) -> list[dict]:
        """Convert ConversationMessage list to OpenAI API format."""
        result = []
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                continue

            if msg.role == MessageRole.TOOL:
                # tool results become separate tool messages in OpenAI format
                for block in msg.blocks:
                    if isinstance(block, ToolResultBlock):
                        result.append({
                            "role":         "tool",
                            "tool_call_id": block.tool_use_id,
                            "content":      block.output,
                        })
                continue

            if msg.role == MessageRole.ASSISTANT:
                content = ""
                tool_calls = []
                for block in msg.blocks:
                    if isinstance(block, TextBlock):
                        content = block.text
                    elif isinstance(block, ToolUseContentBlock):
                        tool_calls.append({
                            "id":   block.id,
                            "type": "function",
                            "function": {
                                "name":      block.name,
                                "arguments": json.dumps(block.input),
                            },
                        })
                entry: dict = {"role": "assistant", "content": content}
                if tool_calls:
                    entry["tool_calls"] = tool_calls
                result.append(entry)
                continue

            # user message
            parts = []
            for block in msg.blocks:
                if isinstance(block, TextBlock):
                    parts.append({"type": "text", "text": block.text})
            result.append({
                "role":    "user",
                "content": parts if len(parts) > 1 else (parts[0]["text"] if parts else ""),
            })

        return result

    # -----------------------------------------------------------------------
    # Headers + cache control
    # -----------------------------------------------------------------------

    def _headers(self) -> dict:
        if self.format == "anthropic":
            return {
                "x-api-key":         self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type":      "application/json",
                "anthropic-beta":    "interleaved-thinking-2025-05-14",
            }
        return {
            "Authorization": f"Bearer {self.api_key}",
            "content-type":  "application/json",
        }

    def _inject_cache_controls(self, body: dict) -> dict:
        """
        Inject cache_control flags for Anthropic prompt caching.
        Marks system prompt and recent stable turns as cacheable.
        Ported from Rust: api/src/prompt_cache.rs inject logic.
        """
        messages = body.get("messages", [])
        if not messages:
            return body

        # mark system as cacheable
        if isinstance(body.get("system"), str):
            body["system"] = [
                {
                    "type":          "text",
                    "text":          body["system"],
                    "cache_control": {"type": "ephemeral"},
                }
            ]

        # mark an older stable turn as cacheable (Anthropic allows 4 breakpoints)
        if len(messages) >= 4:
            idx = len(messages) - 4
            msg = messages[idx]
            content = msg.get("content", [])
            if content and isinstance(content, list) and content:
                content[-1] = {
                    **content[-1],
                    "cache_control": {"type": "ephemeral"},
                }

        return body
