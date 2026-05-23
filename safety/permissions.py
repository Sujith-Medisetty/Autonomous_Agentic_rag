"""
Permission system — 4 modes + per-tool authorization.
Ported from Rust: runtime/src/permissions.rs

Controls what tools Claude can run and when it needs to ask the user.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from safety.bash_validator import PermissionMode


# ---------------------------------------------------------------------------
# Outcome types (ported from Rust)
# ---------------------------------------------------------------------------

@dataclass
class PermissionOutcome:
    allowed: bool
    reason:  str = ""

    @classmethod
    def allow(cls) -> "PermissionOutcome":
        return cls(allowed=True)

    @classmethod
    def deny(cls, reason: str) -> "PermissionOutcome":
        return cls(allowed=False, reason=reason)


# ---------------------------------------------------------------------------
# Per-tool permission requirements
# Ported from Rust: tools/src/lib.rs required_permission field
# ---------------------------------------------------------------------------

TOOL_REQUIRED_MODES: dict[str, PermissionMode] = {
    # read-only tools
    "read_file":      PermissionMode.READ_ONLY,
    "grep_search":    PermissionMode.READ_ONLY,
    "glob_search":    PermissionMode.READ_ONLY,
    "WebFetch":       PermissionMode.READ_ONLY,
    "WebSearch":      PermissionMode.READ_ONLY,
    "TodoWrite":      PermissionMode.READ_ONLY,
    "Sleep":          PermissionMode.READ_ONLY,
    "AskUserQuestion":PermissionMode.READ_ONLY,
    "SendUserMessage":PermissionMode.READ_ONLY,
    "ToolSearch":     PermissionMode.READ_ONLY,

    # workspace write tools
    "write_file":     PermissionMode.WORKSPACE_WRITE,
    "edit_file":      PermissionMode.WORKSPACE_WRITE,

    # full access tools
    "bash":           PermissionMode.FULL_ACCESS,
}

MODE_RANK: dict[PermissionMode, int] = {
    PermissionMode.READ_ONLY:       0,
    PermissionMode.WORKSPACE_WRITE: 1,
    PermissionMode.FULL_ACCESS:     2,
    PermissionMode.PROMPT:          3,
}


# ---------------------------------------------------------------------------
# Permission policy
# Ported from Rust: runtime/src/permissions.rs PermissionPolicy
# ---------------------------------------------------------------------------

class PermissionPolicy:
    """
    Evaluates whether a tool call is allowed under the current permission mode.
    Handles all 4 modes: read-only, workspace-write, full-access, prompt.
    """

    def __init__(
        self,
        mode: PermissionMode = PermissionMode.WORKSPACE_WRITE,
        prompter: Callable[[str, str, str], bool] | None = None,
    ):
        self.mode     = mode
        self.prompter = prompter   # fn(tool_name, input_preview, reason) -> bool

        # session-level approvals: tool_name → always allow
        self._always_allow: set[str] = set()

    def authorize(self, tool_name: str, input_str: str) -> PermissionOutcome:
        """
        Check if this tool call is allowed.
        Returns PermissionOutcome.allow() or PermissionOutcome.deny(reason).

        Ported from Rust: PermissionPolicy::authorize_with_context()
        """
        # session-level always-allow overrides everything
        if tool_name in self._always_allow:
            return PermissionOutcome.allow()

        required = TOOL_REQUIRED_MODES.get(tool_name, PermissionMode.FULL_ACCESS)

        # full access — only blocked by hardcoded patterns (handled by bash_validator)
        if self.mode == PermissionMode.FULL_ACCESS:
            return PermissionOutcome.allow()

        # prompt mode — ask user for every tool call
        if self.mode == PermissionMode.PROMPT:
            return self._prompt_user(tool_name, input_str,
                                     "permission mode is set to prompt")

        # check if active mode satisfies required mode
        active_rank   = MODE_RANK.get(self.mode, 0)
        required_rank = MODE_RANK.get(required, 0)

        if active_rank >= required_rank:
            return PermissionOutcome.allow()

        # mode insufficient — either prompt or deny
        reason = (
            f"Tool '{tool_name}' requires {required.value} mode "
            f"but current mode is {self.mode.value}"
        )

        if self.prompter:
            return self._prompt_user(tool_name, input_str, reason)

        return PermissionOutcome.deny(reason)

    def _prompt_user(
        self,
        tool_name: str,
        input_str: str,
        reason: str,
    ) -> PermissionOutcome:
        """Ask user interactively. Returns allow/deny based on answer."""
        if self.prompter:
            allowed = self.prompter(tool_name, input_str[:200], reason)
            return PermissionOutcome.allow() if allowed else PermissionOutcome.deny("User denied")

        # no prompter available — deny by default
        return PermissionOutcome.deny(reason)

    def always_allow_tool(self, tool_name: str) -> None:
        """Mark a tool as always allowed for this session (user chose 'always allow')."""
        self._always_allow.add(tool_name)


# ---------------------------------------------------------------------------
# Default interactive prompter for terminal use
# ---------------------------------------------------------------------------

def terminal_prompter(tool_name: str, input_preview: str, reason: str) -> bool:
    """
    Ask the user in the terminal whether to allow a tool call.
    Returns True = allow, False = deny.
    """
    print(f"\n\033[33m⚠️  Permission required\033[0m")
    print(f"   Tool:   {tool_name}")
    print(f"   Reason: {reason}")
    if input_preview:
        print(f"   Input:  {input_preview}")
    print()
    print("   [a] Allow once  [A] Always allow  [d] Deny")

    while True:
        try:
            choice = input("   Choice: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            return False

        if choice == "a":
            return True
        elif choice == "A":
            # caller can check and call always_allow_tool
            return True
        elif choice == "d":
            return False
        else:
            print("   Please enter a, A, or d")
