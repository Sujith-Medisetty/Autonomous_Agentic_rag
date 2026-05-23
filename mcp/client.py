"""
MCP (Model Context Protocol) client — JSON-RPC over stdio.
Ported from Rust: runtime/src/mcp_stdio.rs

MCP lets the agent connect to external tool servers:
  - VS Code language server
  - Database connectors
  - Custom APIs
  - File system servers
  - Any MCP-compatible server

Protocol: JSON-RPC 2.0 over subprocess stdin/stdout.
Each server is a subprocess. We write requests to its stdin,
read responses from its stdout.
"""

import json
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any


# Timeouts ported from Rust: mcp_stdio.rs constants
MCP_INITIALIZE_TIMEOUT  = 10.0   # seconds
MCP_LIST_TOOLS_TIMEOUT  = 30.0
MCP_CALL_TOOL_TIMEOUT   = 60.0
MCP_LIST_RES_TIMEOUT    = 30.0


# ---------------------------------------------------------------------------
# JSON-RPC types
# Ported from Rust: mcp_stdio.rs JsonRpcRequest / JsonRpcResponse
# ---------------------------------------------------------------------------

@dataclass
class JsonRpcRequest:
    method:  str
    params:  dict | None
    id:      int | str

    def to_dict(self) -> dict:
        req: dict = {
            "jsonrpc": "2.0",
            "id":      self.id,
            "method":  self.method,
        }
        if self.params is not None:
            req["params"] = self.params
        return req

    def serialize(self) -> bytes:
        return (json.dumps(self.to_dict()) + "\n").encode("utf-8")


@dataclass
class JsonRpcResponse:
    id:     int | str | None
    result: Any   = None
    error:  dict | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @classmethod
    def from_dict(cls, data: dict) -> "JsonRpcResponse":
        return cls(
            id     = data.get("id"),
            result = data.get("result"),
            error  = data.get("error"),
        )


# ---------------------------------------------------------------------------
# MCP tool and resource types
# Ported from Rust: mcp_tool_bridge.rs McpToolInfo / McpResourceInfo
# ---------------------------------------------------------------------------

@dataclass
class McpToolInfo:
    name:         str
    description:  str | None
    input_schema: dict | None = None
    server_name:  str = ""


@dataclass
class McpResourceInfo:
    uri:         str
    name:        str
    description: str | None = None
    mime_type:   str | None = None
    server_name: str = ""


# ---------------------------------------------------------------------------
# MCP stdio client — one per server process
# Ported from Rust: mcp_stdio.rs McpServerManager internals
# ---------------------------------------------------------------------------

class McpStdioClient:
    """
    JSON-RPC client over subprocess stdio.
    Manages one MCP server process.

    Rust equivalent: the per-server logic inside McpServerManager
    """

    def __init__(
        self,
        server_name: str,
        command:     str,
        args:        list[str] | None = None,
        env:         dict | None = None,
        timeout:     float = MCP_CALL_TOOL_TIMEOUT,
    ):
        self.server_name = server_name
        self.command     = command
        self.args        = args or []
        self.env         = env or {}
        self.timeout     = timeout

        self._proc:    subprocess.Popen | None = None
        self._lock     = threading.Lock()
        self._id_counter = 0

    def start(self) -> None:
        """Spawn the server process."""
        import os
        env = os.environ.copy()
        env.update(self.env)

        self._proc = subprocess.Popen(
            [self.command] + self.args,
            stdin  = subprocess.PIPE,
            stdout = subprocess.PIPE,
            stderr = subprocess.PIPE,
            env    = env,
        )

    def initialize(self) -> dict:
        """
        Send MCP initialize handshake.
        Ported from Rust: discover_tools_for_server_once() initialize step
        """
        result = self._call(
            method = "initialize",
            params = {
                "protocolVersion": "2024-11-05",
                "capabilities":    {},
                "clientInfo": {
                    "name":    "autonomous-agent",
                    "version": "0.1.0",
                },
            },
            timeout = MCP_INITIALIZE_TIMEOUT,
        )

        # send initialized notification
        self._notify("notifications/initialized")
        return result or {}

    def list_tools(self) -> list[McpToolInfo]:
        """
        Fetch all tools from this server.
        Ported from Rust: discover_tools_for_server_once() list_tools step
        """
        result = self._call(
            method  = "tools/list",
            params  = None,
            timeout = MCP_LIST_TOOLS_TIMEOUT,
        )

        tools = []
        for t in (result or {}).get("tools", []):
            tools.append(McpToolInfo(
                name         = t.get("name", ""),
                description  = t.get("description"),
                input_schema = t.get("inputSchema"),
                server_name  = self.server_name,
            ))
        return tools

    def list_resources(self) -> list[McpResourceInfo]:
        """
        Fetch all resources from this server.
        Ported from Rust: list_resources_once()
        """
        result = self._call(
            method  = "resources/list",
            params  = None,
            timeout = MCP_LIST_RES_TIMEOUT,
        )

        resources = []
        for r in (result or {}).get("resources", []):
            resources.append(McpResourceInfo(
                uri         = r.get("uri", ""),
                name        = r.get("name", ""),
                description = r.get("description"),
                mime_type   = r.get("mimeType"),
                server_name = self.server_name,
            ))
        return resources

    def read_resource(self, uri: str) -> str:
        """Read a resource by URI. Ported from Rust: read_resource_once()"""
        result = self._call(
            method  = "resources/read",
            params  = {"uri": uri},
            timeout = MCP_LIST_RES_TIMEOUT,
        )

        contents = (result or {}).get("contents", [])
        if not contents:
            return ""
        first = contents[0]
        return first.get("text") or first.get("blob") or ""

    def call_tool(self, tool_name: str, arguments: dict) -> str:
        """
        Invoke a tool on this server.
        Ported from Rust: McpServerManager::call_tool()
        """
        result = self._call(
            method  = "tools/call",
            params  = {"name": tool_name, "arguments": arguments},
            timeout = self.timeout,
        )

        if result is None:
            return "(no result)"

        # extract text content from result
        content = result.get("content", [])
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("data") or ""
                    if text:
                        parts.append(str(text))
            return "\n".join(parts) if parts else str(result)

        return str(result)

    def stop(self) -> None:
        """Terminate the server process."""
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # -----------------------------------------------------------------------
    # Internal JSON-RPC
    # -----------------------------------------------------------------------

    def _next_id(self) -> int:
        self._id_counter += 1
        return self._id_counter

    def _call(
        self,
        method:  str,
        params:  dict | None,
        timeout: float,
    ) -> dict | None:
        """
        Send a JSON-RPC request and wait for response.
        Skips notification messages (no id) that servers may send mid-stream.
        """
        if not self._proc or not self.is_running():
            raise RuntimeError(f"MCP server '{self.server_name}' is not running")

        req_id  = self._next_id()
        request = JsonRpcRequest(method=method, params=params, id=req_id)

        with self._lock:
            try:
                # write request
                self._proc.stdin.write(request.serialize())
                self._proc.stdin.flush()

                # read until we get a response matching our request id
                # skip notifications (messages with no id or mismatched id)
                deadline = time.time() + timeout
                while time.time() < deadline:
                    remaining = deadline - time.time()
                    response_line = self._read_line(min(remaining, timeout))
                    if not response_line:
                        raise RuntimeError(
                            f"MCP server '{self.server_name}' returned empty response"
                        )

                    try:
                        data = json.loads(response_line)
                    except json.JSONDecodeError as e:
                        raise RuntimeError(
                            f"MCP server '{self.server_name}' sent invalid JSON: {e}"
                        )

                    # skip notifications — they have no id
                    if "id" not in data:
                        continue

                    # skip responses for other request ids
                    if data.get("id") != req_id:
                        continue

                    response = JsonRpcResponse.from_dict(data)

                    if response.error:
                        code = response.error.get("code", -1)
                        msg  = response.error.get("message", "unknown error")
                        raise RuntimeError(f"MCP error {code}: {msg}")

                    return response.result

                raise TimeoutError(
                    f"MCP server '{self.server_name}' did not respond within {timeout}s"
                )

            except (TimeoutError, RuntimeError):
                raise
            except Exception as e:
                raise RuntimeError(
                    f"MCP call failed for '{self.server_name}'.{method}: {e}"
                )

    def _notify(self, method: str, params: dict | None = None) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        if not self._proc or not self.is_running():
            return
        notif = json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}})
        try:
            self._proc.stdin.write((notif + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except Exception:
            pass

    def _read_line(self, timeout: float) -> str | None:
        """Read one line from stdout with timeout."""
        import select
        import sys

        start = time.time()
        buf   = b""

        while time.time() - start < timeout:
            # check if data available
            ready = select.select([self._proc.stdout], [], [], 0.1)
            if ready[0]:
                chunk = self._proc.stdout.read(1)
                if chunk == b"\n":
                    return buf.decode("utf-8", errors="replace")
                buf += chunk
            elif self._proc.poll() is not None:
                # process died
                if buf:
                    return buf.decode("utf-8", errors="replace")
                return None

        raise TimeoutError(
            f"MCP server '{self.server_name}' did not respond within {timeout}s"
        )
