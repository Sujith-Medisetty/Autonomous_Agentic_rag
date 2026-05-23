"""
SSE (Server-Sent Events) byte parser.
Ported from Rust: api/src/sse.rs SseParser

Receives raw bytes from the HTTP stream, assembles complete SSE frames,
parses each frame into a dict. Works for both Anthropic and OpenAI formats.
"""

import json


class SSEParser:
    """
    Stateful SSE parser. Feed it raw bytes, get back parsed event dicts.

    Rust equivalent: SseParser in api/src/sse.rs
    Key methods match: push() and finish()
    """

    def __init__(self):
        self.buffer = b""

    def push(self, chunk: bytes) -> list[dict]:
        """
        Feed a raw byte chunk from the HTTP stream.
        Returns list of fully parsed event dicts (may be empty if frame incomplete).

        Rust equivalent: SseParser::push()
        """
        self.buffer += chunk
        events = []

        while True:
            frame = self._next_frame()
            if frame is None:
                break
            event = self._parse_frame(frame)
            if event is not None:
                events.append(event)

        return events

    def finish(self) -> list[dict]:
        """
        Call after stream ends to flush any remaining buffered data.
        Rust equivalent: SseParser::finish()
        """
        if not self.buffer:
            return []

        remaining = self.buffer.decode("utf-8", errors="replace")
        self.buffer = b""
        event = self._parse_frame(remaining)
        return [event] if event is not None else []

    def _next_frame(self) -> str | None:
        """
        Extract one complete SSE frame from the buffer.
        SSE frames are separated by double newlines (\n\n or \r\n\r\n).

        Rust equivalent: SseParser::next_frame()
        """
        for sep in [b"\n\n", b"\r\n\r\n"]:
            pos = self.buffer.find(sep)
            if pos != -1:
                frame_bytes = self.buffer[:pos]
                self.buffer = self.buffer[pos + len(sep):]
                return frame_bytes.decode("utf-8", errors="replace")
        return None

    def _parse_frame(self, frame: str) -> dict | None:
        """
        Parse one SSE frame string into a dict.
        Handles: comments, event names, data lines, [DONE] marker, pings.

        Rust equivalent: parse_frame_with_provider() in api/src/sse.rs
        """
        lines = frame.strip().splitlines()
        data_lines = []
        event_name = None

        for line in lines:
            if line.startswith(":"):
                continue                          # SSE comment, ignore
            if line.startswith("event:"):
                event_name = line[6:].strip()
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())

        if event_name == "ping":
            return None                           # keepalive, ignore

        if not data_lines:
            return None

        payload = "\n".join(data_lines)

        if payload == "[DONE]":
            return None                           # OpenAI stream end marker

        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return None                           # skip malformed frames
