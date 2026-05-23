"""
The agentic loop — core of the entire system.
Ported from Rust: runtime/src/conversation.rs ConversationRuntime + run_turn()

Phase 5 update: MCP tool bridge wired in.
"""

import json
from dataclasses import dataclass, field

from api.http_client import HTTPClient
from api.types import (
    ApiRequest,
    AssistantResponse,
    TextBlock,
    ThinkingBlock,
    ToolUseContentBlock,
    ToolResultBlock,
    ConversationMessage,
    MessageRole,
    TokenUsage,
)
from core.session import Session
from core.token_counter import TokenCounter
from core.compaction import (
    CompactionConfig,
    should_compact,
    compact_session,
    estimate_session_tokens,
)
from safety.bash_validator import validate_command, PermissionMode, ValidationStatus
from safety.permissions import PermissionPolicy, PermissionOutcome
from safety.sandbox import SandboxStatus, SandboxResult, execute_sandboxed
from safety.hooks import HookRunner, HookResult
from tools.registry import ToolRegistry

# Tools blocked in plan mode — Claude can read/search but not change anything
# Ported from Rust: EnterPlanMode behaviour
_PLAN_MODE_BLOCKED_TOOLS = {
    "bash", "write_file", "edit_file",
    "git", "github",
    "WorkerCreate", "WorkerSendPrompt",
    "TaskCreate",
}


@dataclass
class TurnSummary:
    text:            str
    thinking:        str
    tool_calls_made: int
    iterations:      int
    usage:           TokenUsage
    compacted:       bool = False


class AgentLoop:
    """
    The agentic loop with full safety + MCP layer.
    Ported from Rust: runtime/src/conversation.rs ConversationRuntime
    """

    def __init__(
        self,
        session:           Session,
        client:            HTTPClient,
        tools:             ToolRegistry,
        system_prompt:     str,
        token_counter:     TokenCounter,
        permission_policy: PermissionPolicy | None = None,
        sandbox_status:    SandboxStatus | None = None,
        hook_runner:       HookRunner | None = None,
        compaction_config: CompactionConfig | None = None,
        mcp_bridge        = None,
        on_text            = None,
        on_thinking        = None,
        on_tool_start      = None,
        on_tool_end        = None,
        on_safety_block    = None,
    ):
        self.session      = session
        self.client            = client
        self.tools             = tools
        self.system_prompt     = system_prompt
        self.tokens            = token_counter
        self.permissions       = permission_policy or PermissionPolicy()
        self.sandbox           = sandbox_status
        self.hooks             = hook_runner or HookRunner()
        self.compaction_config = compaction_config or CompactionConfig()
        self.mcp_bridge        = mcp_bridge   # McpToolBridge | None

        # display callbacks
        self.on_text          = on_text
        self.on_thinking      = on_thinking
        self.on_tool_start    = on_tool_start
        self.on_tool_end      = on_tool_end
        self.on_safety_block  = on_safety_block

        # plan mode — when True Claude explores/plans but cannot execute writes
        # Ported from Rust: EnterPlanMode / ExitPlanMode tools
        self.plan_mode        = False
        self._plan_mode_stack = []   # supports nested enter/exit

    def enter_plan_mode(self) -> str:
        """
        Switch to plan-only mode. Claude can read/search but NOT write/bash/git.
        Ported from Rust: EnterPlanMode tool.
        """
        self._plan_mode_stack.append(self.plan_mode)
        self.plan_mode = True
        return (
            "Plan mode ON.\n"
            "I will now explore the codebase and build a complete plan.\n"
            "I will NOT make any changes until you approve.\n"
            "Type /plan off or call ExitPlanMode when ready to execute."
        )

    def exit_plan_mode(self) -> str:
        """
        Restore previous mode.
        Ported from Rust: ExitPlanMode tool.
        """
        self.plan_mode = self._plan_mode_stack.pop() if self._plan_mode_stack else False
        return "Plan mode OFF. Ready to execute changes."

    def run_turn(self, user_input: str) -> TurnSummary:
        """
        Process one user message through the full agentic loop.
        Ported from Rust: ConversationRuntime::run_turn()
        """
        # check compaction before starting
        compacted = self._maybe_compact()

        self.session.push_user_text(user_input)

        iterations     = 0
        total_tools    = 0
        final_text     = ""
        final_thinking = ""
        max_iterations = getattr(self, "max_iterations", 50)

        while True:
            iterations += 1
            if iterations > max_iterations:
                raise RuntimeError(
                    f"Agent loop exceeded {max_iterations} iterations."
                )

            # include MCP tools in every request so Claude knows about them
            all_tools = self.tools.definitions()
            if self.mcp_bridge:
                all_tools = all_tools + self.mcp_bridge.get_tool_definitions()
                all_tools = all_tools + self.mcp_bridge.get_resource_definitions()

            request = ApiRequest(
                system_prompt = self.system_prompt,
                messages      = self.session.messages,
                tools         = all_tools,
            )

            response: AssistantResponse = self.client.stream(
                request,
                on_text     = self.on_text,
                on_thinking = self.on_thinking,
            )

            self.tokens.record(response.usage)

            self.session.push_assistant_response(
                text       = response.text,
                thinking   = response.thinking,
                tool_calls = response.tool_calls,
                usage      = response.usage,
            )

            final_text     = response.text
            final_thinking = response.thinking

            if not response.tool_calls:
                break

            for tool_call in response.tool_calls:
                total_tools += 1
                input_str    = json.dumps(tool_call.input)

                # ── 0. plan mode gate ─────────────────────────────────────
                # In plan mode Claude can search/read but NOT write/execute
                # Same behaviour as Rust EnterPlanMode
                if self.plan_mode and tool_call.name in _PLAN_MODE_BLOCKED_TOOLS:
                    reason = (
                        f"Plan mode is ON — '{tool_call.name}' is blocked. "
                        f"I can only read and search right now. "
                        f"Show me your plan and I'll execute once you approve."
                    )
                    self._push_error(tool_call.id, tool_call.name, reason)
                    if self.on_safety_block:
                        self.on_safety_block(tool_call.name, reason)
                    continue

                # ── 1. pre-hook ──────────────────────────────────────────
                hook_result = self.hooks.pre_tool_use(tool_call.name, input_str)

                if hook_result.denied or hook_result.failed:
                    reason = "; ".join(hook_result.messages) or \
                             f"Pre-hook blocked tool '{tool_call.name}'"
                    self._push_error(tool_call.id, tool_call.name, reason)
                    if self.on_safety_block:
                        self.on_safety_block(tool_call.name, reason)
                    continue

                # hook can modify the input
                effective_input = hook_result.updated_input or input_str
                effective_input_dict = json.loads(effective_input) \
                    if hook_result.updated_input else tool_call.input

                # ── 2. permission check ──────────────────────────────────
                perm = self.permissions.authorize(tool_call.name, effective_input)

                if not perm.allowed:
                    self._push_error(tool_call.id, tool_call.name, perm.reason)
                    if self.on_safety_block:
                        self.on_safety_block(tool_call.name, perm.reason)
                    continue

                # ── 3. bash validation (bash tool only) ──────────────────
                if tool_call.name == "bash":
                    command    = effective_input_dict.get("command", "")
                    workspace  = self.session.workspace_root or "."
                    mode       = self.permissions.mode
                    val_result = validate_command(command, mode, workspace)

                    if val_result.is_blocked:
                        self._push_error(tool_call.id, tool_call.name, val_result.message)
                        if self.on_safety_block:
                            self.on_safety_block(tool_call.name, val_result.message)
                        continue

                    if val_result.is_warning:
                        # warn but allow — append warning to result later
                        print(f"\n\033[33m⚠️  {val_result.message}\033[0m")

                # ── 4. execute tool ──────────────────────────────────────
                if self.on_tool_start:
                    self.on_tool_start(tool_call.name, effective_input_dict)

                output, is_error = self._execute_tool(
                    tool_call.name,
                    effective_input_dict,
                )

                # ── 5. post-hook ─────────────────────────────────────────
                if is_error:
                    post = self.hooks.post_tool_failure(
                        tool_call.name, effective_input, output
                    )
                else:
                    post = self.hooks.post_tool_use(
                        tool_call.name, effective_input, output
                    )

                # append hook messages to output
                if post.messages:
                    output += "\n" + "\n".join(post.messages)

                if self.on_tool_end:
                    self.on_tool_end(tool_call.name, output, is_error)

                self.session.push_tool_result(
                    tool_use_id = tool_call.id,
                    tool_name   = tool_call.name,
                    output      = output,
                    is_error    = is_error,
                )

        return TurnSummary(
            text            = final_text,
            thinking        = final_thinking,
            tool_calls_made = total_tools,
            iterations      = iterations,
            usage           = self.tokens.cumulative,
            compacted       = compacted,
        )

    def _execute_tool(
        self,
        tool_name: str,
        input_dict: dict,
    ) -> tuple[str, bool]:
        """
        Execute a tool.

        bash ALWAYS goes through this function's explicit handling.
        It NEVER reaches self.tools.execute() for bash — that path
        would bypass the sandbox. This is the fix for the sandbox bypass.

        Ported from Rust: tool execution in run_turn()
        """
        if tool_name == "bash":
            command     = input_dict.get("command", "")
            timeout_ms  = input_dict.get("timeout_ms", 120_000)
            timeout_sec = timeout_ms / 1000.0

            if self.sandbox and self.sandbox.active:
                # sandboxed execution — Docker or unshare
                result = execute_sandboxed(command, self.sandbox, timeout_sec)
            else:
                # no sandbox available — run direct but still validated
                from tools.bash import execute_bash, BashInput
                raw    = execute_bash(BashInput(
                    command           = command,
                    timeout_ms        = input_dict.get("timeout_ms"),
                    run_in_background = input_dict.get("run_in_background", False),
                ))
                result = SandboxResult(
                    stdout    = raw.stdout,
                    stderr    = raw.stderr,
                    exit_code = raw.exit_code,
                )

            parts = []
            if result.stdout:
                parts.append(result.stdout)
            if result.stderr:
                parts.append(f"[stderr]\n{result.stderr}")
            if result.exit_code != 0:
                parts.append(f"[exit code: {result.exit_code}]")
            if getattr(result, "interrupted", False):
                parts.append("[interrupted: timed out]")

            output   = "\n".join(parts) if parts else "(no output)"
            is_error = result.exit_code != 0
            return output, is_error

        # MCP resource tool — check BEFORE is_mcp_tool
        # resource tool names contain __resource__ which must be handled separately
        if self.mcp_bridge and "__resource__" in tool_name:
            return self.mcp_bridge.read_resource(tool_name)

        # MCP tool — route through bridge
        if self.mcp_bridge and self.mcp_bridge.is_mcp_tool(tool_name):
            return self.mcp_bridge.execute(tool_name, input_dict)

        # all non-bash, non-MCP tools go through registry
        return self.tools.execute(tool_name, input_dict)

    def _push_error(self, tool_use_id: str, tool_name: str, reason: str) -> None:
        """Push a denied/blocked tool result to session."""
        self.session.push_tool_result(
            tool_use_id = tool_use_id,
            tool_name   = tool_name,
            output      = reason,
            is_error    = True,
        )

    def _maybe_compact(self) -> bool:
        """
        Check if session needs compaction and compact if so.
        Ported from Rust: ConversationRuntime::maybe_auto_compact()
        """
        if not should_compact(self.session, self.compaction_config):
            return False

        estimated = estimate_session_tokens(self.session)
        print(
            f"\n\033[2m[auto-compact: session at ~{estimated:,} tokens, "
            f"summarizing old messages...]\033[0m"
        )

        result = compact_session(self.session, self.compaction_config)
        self.session = result.new_session

        print(
            f"\033[2m[compacted: removed {result.removed_message_count} messages]\033[0m\n"
        )
        return True
