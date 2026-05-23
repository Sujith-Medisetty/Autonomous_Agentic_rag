"""
MCP tool bridge — exposes MCP server tools to the agent loop.
Ported from Rust: runtime/src/mcp_tool_bridge.rs

Registers each MCP tool as a callable tool in the ToolRegistry.
Claude sees MCP tools exactly like built-in tools — same interface.
"""

from api.types import ToolDefinition
from mcp.server_manager import McpServerManager


class McpToolBridge:
    """
    Bridges MCP server tools into the agent's tool registry.
    Ported from Rust: mcp_tool_bridge.rs McpToolRegistry

    After calling register(), the tool registry gains new tools
    for every tool available on connected MCP servers.
    Claude can call them just like bash or read_file.
    """

    def __init__(self, manager: McpServerManager):
        self.manager = manager

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """
        Return ToolDefinitions for all MCP tools.
        These get included in every API request so Claude knows about them.
        Ported from Rust: McpToolRegistry tool surface exposure.
        """
        definitions = []

        for tool in self.manager.all_tools():
            # prefix tool name with server name: filesystem__read_file
            full_name = f"{tool.server_name}__{tool.name}"

            definitions.append(ToolDefinition(
                name        = full_name,
                description = (
                    f"[MCP:{tool.server_name}] "
                    + (tool.description or tool.name)
                ),
                input_schema = tool.input_schema or {
                    "type":                 "object",
                    "properties":           {},
                    "additionalProperties": True,
                },
            ))

        return definitions

    def execute(self, full_tool_name: str, input_dict: dict) -> tuple[str, bool]:
        """
        Execute an MCP tool. Returns (output, is_error).
        Called by the agent loop when Claude requests an MCP tool.
        Ported from Rust: McpToolRegistry::execute() dispatch path.
        """
        try:
            result = self.manager.call_tool(full_tool_name, input_dict)
            return result, False
        except Exception as e:
            return f"MCP tool failed: {e}", True

    def is_mcp_tool(self, tool_name: str) -> bool:
        """Check if a tool name belongs to an MCP server."""
        if "__" in tool_name:
            server = tool_name.split("__")[0]
            return server in {
                s.server_name for s in self.manager.server_states()
            }
        return False

    def get_resource_definitions(self) -> list[ToolDefinition]:
        """
        Expose MCP resources as readable tools.
        Each resource becomes a read_<server>_resource tool.
        """
        definitions = []
        for res in self.manager.all_resources():
            tool_name = f"{res.server_name}__resource__{res.name}"
            definitions.append(ToolDefinition(
                name        = tool_name,
                description = (
                    f"[MCP Resource:{res.server_name}] "
                    + (res.description or res.name)
                    + f" (uri: {res.uri})"
                ),
                input_schema = {
                    "type":       "object",
                    "properties": {},
                },
            ))
        return definitions

    def read_resource(self, full_resource_name: str) -> tuple[str, bool]:
        """Execute a resource read."""
        parts = full_resource_name.split("__resource__", 1)
        if len(parts) != 2:
            return f"Invalid resource tool name: {full_resource_name}", True

        server_name = parts[0]
        resource_name = parts[1]

        # find URI for this resource name
        for state in self.manager.server_states():
            if state.server_name == server_name:
                for res in state.resources:
                    if res.name == resource_name:
                        try:
                            content = self.manager.read_resource(res.uri)
                            return content, False
                        except Exception as e:
                            return f"Failed to read resource: {e}", True

        return f"Resource not found: {resource_name}", True
