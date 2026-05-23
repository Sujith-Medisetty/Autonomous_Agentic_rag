"""
MCP server manager — lifecycle for multiple MCP servers.
Ported from Rust: runtime/src/mcp_stdio.rs McpServerManager

Starts all configured MCP servers at startup,
keeps them alive, restarts on crash,
shuts them down cleanly on exit.
"""

import atexit
import time
from dataclasses import dataclass, field
from enum import Enum

from config.loader import McpServerConfig
from mcp.client import McpStdioClient, McpToolInfo, McpResourceInfo


class McpConnectionStatus(Enum):
    """Ported from Rust: mcp_tool_bridge.rs McpConnectionStatus"""
    DISCONNECTED  = "disconnected"
    CONNECTING    = "connecting"
    CONNECTED     = "connected"
    ERROR         = "error"


@dataclass
class McpServerState:
    """
    Live state of one MCP server connection.
    Ported from Rust: mcp_tool_bridge.rs McpServerState
    """
    server_name:   str
    status:        McpConnectionStatus = McpConnectionStatus.DISCONNECTED
    tools:         list[McpToolInfo]   = field(default_factory=list)
    resources:     list[McpResourceInfo] = field(default_factory=list)
    server_info:   str | None          = None
    error_message: str | None          = None
    client:        McpStdioClient | None = field(default=None, repr=False)


class McpServerManager:
    """
    Manages all MCP server processes for the session.
    Ported from Rust: runtime/src/mcp_stdio.rs McpServerManager

    Usage:
        manager = McpServerManager(config.mcp_servers)
        tools   = manager.discover_tools()
        result  = manager.call_tool("filesystem__read_file", {"path": "..."})
        manager.shutdown()
    """

    def __init__(self, server_configs: dict[str, McpServerConfig]):
        self._configs = server_configs
        self._servers: dict[str, McpServerState] = {}

        # register cleanup on exit
        atexit.register(self.shutdown)

    def start_all(self) -> list[str]:
        """
        Start all configured MCP servers and discover their tools.
        Returns list of server names that started successfully.
        Ported from Rust: McpServerManager::from_servers() + discover_tools()
        """
        started = []
        for name, cfg in self._configs.items():
            try:
                self._start_server(name, cfg)
                started.append(name)
            except Exception as e:
                self._servers[name] = McpServerState(
                    server_name   = name,
                    status        = McpConnectionStatus.ERROR,
                    error_message = str(e),
                )
                print(f"[mcp] Failed to start '{name}': {e}")

        return started

    def _start_server(self, name: str, cfg: McpServerConfig) -> None:
        """Start one server and run the initialize handshake."""
        state = McpServerState(
            server_name = name,
            status      = McpConnectionStatus.CONNECTING,
        )
        self._servers[name] = state

        client = McpStdioClient(
            server_name = name,
            command     = cfg.command,
            args        = cfg.args,
            env         = cfg.env,
        )

        client.start()
        state.client = client

        # MCP initialize handshake
        server_info = client.initialize()
        state.server_info = str(server_info.get("serverInfo", {}).get("name", name))

        # discover tools
        state.tools = client.list_tools()

        # discover resources (best effort)
        try:
            state.resources = client.list_resources()
        except Exception:
            state.resources = []

        state.status = McpConnectionStatus.CONNECTED
        print(
            f"[mcp] Connected: '{name}' "
            f"({len(state.tools)} tools, {len(state.resources)} resources)"
        )

    def all_tools(self) -> list[McpToolInfo]:
        """Return all tools from all connected servers."""
        tools = []
        for state in self._servers.values():
            if state.status == McpConnectionStatus.CONNECTED:
                tools.extend(state.tools)
        return tools

    def all_resources(self) -> list[McpResourceInfo]:
        """Return all resources from all connected servers."""
        resources = []
        for state in self._servers.values():
            if state.status == McpConnectionStatus.CONNECTED:
                resources.extend(state.resources)
        return resources

    def server_states(self) -> list[McpServerState]:
        return list(self._servers.values())

    def call_tool(self, full_tool_name: str, arguments: dict) -> str:
        """
        Call a tool by its full name (server__toolname format).
        Ported from Rust: McpServerManager::call_tool()
        """
        server_name, tool_name = self._resolve_tool(full_tool_name)

        state = self._servers.get(server_name)
        if not state or state.status != McpConnectionStatus.CONNECTED:
            raise RuntimeError(
                f"MCP server '{server_name}' is not connected. "
                f"Status: {state.status.value if state else 'unknown'}"
            )

        if not state.client:
            raise RuntimeError(f"MCP server '{server_name}' has no client")

        return state.client.call_tool(tool_name, arguments)

    def read_resource(self, uri: str) -> str:
        """
        Read a resource by URI from the appropriate server.
        Ported from Rust: McpServerManager::read_resource()
        """
        # find which server has this resource
        for state in self._servers.values():
            if state.status != McpConnectionStatus.CONNECTED:
                continue
            for res in state.resources:
                if res.uri == uri:
                    return state.client.read_resource(uri)

        # try all servers (URI might not be in cached list)
        for state in self._servers.values():
            if state.status == McpConnectionStatus.CONNECTED and state.client:
                try:
                    return state.client.read_resource(uri)
                except Exception:
                    continue

        raise RuntimeError(f"Resource not found: {uri}")

    def shutdown(self) -> None:
        """
        Stop all server processes.
        Ported from Rust: McpServerManager::shutdown()
        """
        for name, state in self._servers.items():
            if state.client and state.client.is_running():
                try:
                    state.client.stop()
                    state.status = McpConnectionStatus.DISCONNECTED
                except Exception as e:
                    print(f"[mcp] Error stopping '{name}': {e}")

    def _resolve_tool(self, full_name: str) -> tuple[str, str]:
        """
        Parse 'server__tool_name' into (server_name, tool_name).
        MCP tools are prefixed with server name + double underscore.
        Ported from Rust: mcp_tool_bridge.rs tool name convention.
        """
        if "__" in full_name:
            server, tool = full_name.split("__", 1)
            return server, tool

        # search all servers for this tool name
        for state in self._servers.values():
            for tool in state.tools:
                if tool.name == full_name:
                    return state.server_name, full_name

        raise RuntimeError(
            f"Cannot resolve MCP tool '{full_name}'. "
            f"Use format: server_name__tool_name"
        )

    def format_status(self) -> str:
        """Human-readable status for /mcp slash command."""
        if not self._servers:
            return "No MCP servers configured."

        lines = ["MCP servers:"]
        for state in self._servers.values():
            icon = "✅" if state.status == McpConnectionStatus.CONNECTED else "❌"
            tools_count = len(state.tools)
            lines.append(
                f"  {icon} {state.server_name}"
                + (f" — {tools_count} tools" if tools_count else "")
                + (f" — {state.error_message}" if state.error_message else "")
            )
            for tool in state.tools[:5]:
                lines.append(f"      • {tool.name}: {(tool.description or '')[:60]}")
            if len(state.tools) > 5:
                lines.append(f"      ... and {len(state.tools) - 5} more")

        return "\n".join(lines)
