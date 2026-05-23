"""
Config loader — reads .agent.json and merges with env + CLI.
Ported from Rust: runtime/src/config.rs

Config hierarchy (highest priority first):
  CLI flags > environment variables > .agent.json (project) > ~/.agent/settings.json (user)
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from safety.bash_validator import PermissionMode


@dataclass
class HookConfig:
    pre_tool_use:      str | None = None
    post_tool_use:     str | None = None
    post_tool_failure: str | None = None


@dataclass
class SandboxConfig:
    enabled:          bool = True
    network_isolated: bool = True
    docker_image:     str  = "python:3.11-slim"


@dataclass
class McpServerConfig:
    command: str
    args:    list[str]  = field(default_factory=list)
    env:     dict       = field(default_factory=dict)


@dataclass
class AgentConfig:
    """
    Fully merged runtime config.
    Ported from Rust: config.rs RuntimeConfig / RuntimeFeatureConfig
    """
    provider:         str             = "anthropic"
    model:            str             = "claude-opus-4-6"
    permission_mode:  PermissionMode  = PermissionMode.WORKSPACE_WRITE
    thinking:         bool            = False
    thinking_budget:  int             = 10000
    max_iterations:   int             = 50
    workspace:        str             = "."
    sandbox:          SandboxConfig   = field(default_factory=SandboxConfig)
    hooks:            HookConfig      = field(default_factory=HookConfig)
    mcp_servers:      dict[str, McpServerConfig] = field(default_factory=dict)


_MODE_MAP = {
    "read-only":          PermissionMode.READ_ONLY,
    "workspace-write":    PermissionMode.WORKSPACE_WRITE,
    "danger-full-access": PermissionMode.FULL_ACCESS,
    "prompt":             PermissionMode.PROMPT,
}


def load_config(
    workspace:       str  = ".",
    cli_provider:    str | None = None,
    cli_model:       str | None = None,
    cli_permission:  str | None = None,
) -> AgentConfig:
    """
    Load and merge config from all sources.
    Ported from Rust: config.rs ConfigLoader::load()
    """
    config = AgentConfig(workspace=str(Path(workspace).resolve()))

    # 1. user-level config (~/.agent/settings.json)
    user_config_path = Path.home() / ".agent" / "settings.json"
    if user_config_path.exists():
        _merge_json_config(config, user_config_path)

    # 2. project-level config (.agent.json in workspace)
    project_config_path = Path(workspace) / ".agent.json"
    if project_config_path.exists():
        _merge_json_config(config, project_config_path)

    # 3. environment variables (higher priority than files)
    _merge_env(config)

    # 4. CLI flags (highest priority)
    if cli_provider:
        config.provider = cli_provider
    if cli_model:
        config.model = cli_model
    if cli_permission and cli_permission in _MODE_MAP:
        config.permission_mode = _MODE_MAP[cli_permission]

    return config


def _merge_json_config(config: AgentConfig, path: Path) -> None:
    """Read a JSON config file and merge into config."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return

    if "provider" in data:
        config.provider = data["provider"]
    if "model" in data:
        config.model = data["model"]
    if "permission_mode" in data:
        mode = _MODE_MAP.get(data["permission_mode"])
        if mode:
            config.permission_mode = mode
    if "thinking" in data:
        config.thinking = bool(data["thinking"])
    if "thinking_budget" in data:
        config.thinking_budget = int(data["thinking_budget"])
    if "max_iterations" in data:
        config.max_iterations = int(data["max_iterations"])

    # sandbox config
    if "sandbox" in data:
        s = data["sandbox"]
        if "enabled" in s:
            config.sandbox.enabled = bool(s["enabled"])
        if "network_isolated" in s:
            config.sandbox.network_isolated = bool(s["network_isolated"])
        if "docker_image" in s:
            config.sandbox.docker_image = str(s["docker_image"])

    # hooks config
    if "hooks" in data:
        h = data["hooks"]
        config.hooks.pre_tool_use      = h.get("pre_tool_use")
        config.hooks.post_tool_use     = h.get("post_tool_use")
        config.hooks.post_tool_failure = h.get("post_tool_failure")

    # MCP servers
    if "mcp_servers" in data:
        for name, spec in data["mcp_servers"].items():
            config.mcp_servers[name] = McpServerConfig(
                command = spec.get("command", ""),
                args    = spec.get("args", []),
                env     = spec.get("env", {}),
            )


def _merge_env(config: AgentConfig) -> None:
    """Override config from environment variables."""
    if v := os.getenv("AGENT_PROVIDER"):
        config.provider = v
    if v := os.getenv("AGENT_MODEL"):
        config.model = v
    if v := os.getenv("AGENT_PERMISSION_MODE"):
        mode = _MODE_MAP.get(v)
        if mode:
            config.permission_mode = mode
    if v := os.getenv("AGENT_THINKING"):
        config.thinking = v.lower() == "true"
    if v := os.getenv("AGENT_THINKING_BUDGET"):
        config.thinking_budget = int(v)
    if v := os.getenv("AGENT_MAX_ITERATIONS"):
        config.max_iterations = int(v)
    if v := os.getenv("AGENT_WORKSPACE"):
        config.workspace = v
