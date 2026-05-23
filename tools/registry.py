"""
Tool registry — defines all tools and dispatches calls.
Ported from Rust: tools/src/lib.rs mvp_tool_specs() + GlobalToolRegistry

Each tool has:
- name: what Claude calls it
- description: what Claude knows about it
- input_schema: JSON schema Claude must follow
- handler: Python function that executes it
"""

import json
from dataclasses import dataclass
from typing import Callable

from api.types import ToolDefinition
from tools.bash import BashInput, BashOutput, execute_bash
from tools.file_ops import (
    GlobSearchOutput,
    GrepSearchOutput,
    ReadFileOutput,
    edit_file,
    glob_search,
    grep_search,
    read_file,
    write_file,
)
from tools.web import web_fetch, web_search
from tools.utils import (
    ask_user_question,
    send_user_message,
    sleep_tool,
    todo_write,
    tool_search,
)
from tools.git import (
    git_status, git_diff, git_log, git_show,
    git_current_branch, git_list_branches,
    git_create_branch, git_checkout,
    git_add, git_commit, git_push, git_pull,
    git_stash, git_stash_pop, git_remote_url,
)
from tools.github import (
    get_issue, list_issues, comment_on_issue,
    create_branch as gh_create_branch, list_branches as gh_list_branches,
    create_pr, get_pr, list_prs,
    get_repo_info, get_file_content,
)
from tools.tasks import get_registry as get_task_registry
from tools.notebook import notebook_edit, notebook_insert_cell, notebook_read
from tools.plugins import get_plugin_registry
from tools.workers import get_worker_registry, WorkerStatus


@dataclass
class ToolSpec:
    name:        str
    description: str
    schema:      dict
    handler:     Callable


# Tools that MCP servers can replace.
# Key = our tool name, Value = MCP server name that covers it.
MCP_REPLACEABLE = {
    "read_file":   "filesystem",
    "write_file":  "filesystem",
    "edit_file":   "filesystem",
    "WebFetch":    "fetch",        # fetch MCP converts HTML→markdown, cleaner than ours
    "WebSearch":   "brave-search",
    "github":      "github",
}

# Tools that are NEVER replaced by MCP — always registered.
MCP_IRREPLACEABLE = {
    "bash", "grep_search", "glob_search",
    "git", "TodoWrite", "Sleep",
    "AskUserQuestion", "SendUserMessage", "ToolSearch",
}


class ToolRegistry:
    """
    Holds all available tools.
    Ported from Rust: tools/src/lib.rs GlobalToolRegistry

    Smart MCP deduplication: if an MCP server covers one of our tools,
    we skip registering ours — Claude uses the MCP version instead.
    """

    def __init__(self, mcp_server_names: list[str] | None = None):
        self._tools: dict[str, ToolSpec] = {}
        self._mcp_covered: set[str] = set()
        self._loop_ref = None   # set by main.py so plan mode tools can access loop state

        if mcp_server_names:
            for tool_name, mcp_server in MCP_REPLACEABLE.items():
                if any(mcp_server in name for name in mcp_server_names):
                    self._mcp_covered.add(tool_name)

        self._register_builtin_tools()

    def _should_register(self, tool_name: str) -> bool:
        """Skip tools already covered by a configured MCP server."""
        return tool_name not in self._mcp_covered

    def _register_builtin_tools(self) -> None:
        """Register all built-in tools. Ported from Rust: mvp_tool_specs()"""
        self._register(ToolSpec(
            name        = "bash",
            description = (
                "Execute a shell command in the current workspace. "
                "Use for running tests, installing packages, git operations, "
                "and any shell task. Avoid destructive commands."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "command":            {"type": "string"},
                    "timeout_ms":         {"type": "integer", "minimum": 1},
                    "description":        {"type": "string"},
                    "run_in_background":  {"type": "boolean"},
                },
                "required":              ["command"],
                "additionalProperties":  False,
            },
            handler = self._handle_bash,
        ))

        self._register(ToolSpec(
            name        = "read_file",
            description = (
                "Read a text file from the workspace. "
                "Use offset and limit to read large files in windows."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "path":   {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit":  {"type": "integer", "minimum": 1},
                },
                "required":             ["path"],
                "additionalProperties": False,
            },
            handler = self._handle_read_file,
        ))

        self._register(ToolSpec(
            name        = "write_file",
            description = (
                "Write content to a file. Creates the file and parent "
                "directories if they don't exist. Overwrites if it exists."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "path":    {"type": "string"},
                    "content": {"type": "string"},
                },
                "required":             ["path", "content"],
                "additionalProperties": False,
            },
            handler = self._handle_write_file,
        ))

        self._register(ToolSpec(
            name        = "edit_file",
            description = (
                "Replace exact text in a file. "
                "old_string must match the file content exactly including whitespace. "
                "Use replace_all to replace every occurrence."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "path":        {"type": "string"},
                    "old_string":  {"type": "string"},
                    "new_string":  {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required":             ["path", "old_string", "new_string"],
                "additionalProperties": False,
            },
            handler = self._handle_edit_file,
        ))

        self._register(ToolSpec(
            name        = "grep_search",
            description = (
                "Search for a regex pattern across files recursively. "
                "Returns matching lines with context. "
                "Use for finding code, functions, variables across the codebase."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "pattern":        {"type": "string"},
                    "path":           {"type": "string"},
                    "case_sensitive": {"type": "boolean"},
                    "context_lines":  {"type": "integer", "minimum": 0},
                    "include":        {"type": "string"},
                    "max_results":    {"type": "integer", "minimum": 1},
                },
                "required":             ["pattern"],
                "additionalProperties": False,
            },
            handler = self._handle_grep_search,
        ))

        self._register(ToolSpec(
            name        = "glob_search",
            description = (
                "Find files by glob pattern. "
                "Use to locate files by name or extension. "
                "Examples: '**/*.py', 'src/**/*.ts', '**/test_*.py'"
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "pattern":     {"type": "string"},
                    "path":        {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1},
                },
                "required":             ["pattern"],
                "additionalProperties": False,
            },
            handler = self._handle_glob_search,
        ))

        self._register(ToolSpec(
            name        = "WebFetch",
            description = (
                "Fetch a URL and return its text content. "
                "Use to read documentation, API references, web pages."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "url":     {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required":             ["url"],
                "additionalProperties": False,
            },
            handler = self._handle_web_fetch,
        ))

        self._register(ToolSpec(
            name        = "WebSearch",
            description = (
                "Search the web for information. "
                "Use to find solutions, documentation, examples, error fixes."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "query":       {"type": "string"},
                    "num_results": {"type": "integer", "minimum": 1},
                },
                "required":             ["query"],
                "additionalProperties": False,
            },
            handler = self._handle_web_search,
        ))

        self._register(ToolSpec(
            name        = "TodoWrite",
            description = (
                "Create or update your todo list to track tasks. "
                "Use at the start of complex tasks and update as you complete steps. "
                "Status: pending | in_progress | completed. Priority: high | medium | low."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id":       {"type": "string"},
                                "content":  {"type": "string"},
                                "status":   {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                                "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                            },
                            "required": ["id", "content", "status", "priority"],
                        },
                    },
                },
                "required":             ["todos"],
                "additionalProperties": False,
            },
            handler = self._handle_todo_write,
        ))

        self._register(ToolSpec(
            name        = "Sleep",
            description = (
                "Wait for N seconds. "
                "Use to wait for background processes, builds, or servers to start."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "minimum": 0.1, "maximum": 300},
                },
                "required":             ["seconds"],
                "additionalProperties": False,
            },
            handler = self._handle_sleep,
        ))

        self._register(ToolSpec(
            name        = "AskUserQuestion",
            description = (
                "Ask the user a clarifying question and wait for their answer. "
                "Use when you need more information before proceeding. "
                "Be specific — ask one clear question at a time."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                },
                "required":             ["question"],
                "additionalProperties": False,
            },
            handler = self._handle_ask_user,
        ))

        self._register(ToolSpec(
            name        = "SendUserMessage",
            description = (
                "Send a message or status update to the user. "
                "Use to report progress on long tasks, "
                "notify about important findings, or deliver results."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "message": {"type": "string"},
                },
                "required":             ["message"],
                "additionalProperties": False,
            },
            handler = self._handle_send_message,
        ))

        self._register(ToolSpec(
            name        = "ToolSearch",
            description = (
                "Search for available tools by name or description keyword. "
                "Use when you're unsure what tools are available for a task."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                },
                "required":             ["query"],
                "additionalProperties": False,
            },
            handler = self._handle_tool_search,
        ))

        self._register(ToolSpec(
            name        = "git",
            description = (
                "Run git operations: status, diff, log, branch, commit, push, pull. "
                "Use action to specify what to do. "
                "Actions: status, diff, log, show, branch, create_branch, checkout, "
                "add, commit, push, pull, stash, stash_pop, current_branch, remote_url."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "action":  {"type": "string"},
                    "message": {"type": "string"},
                    "branch":  {"type": "string"},
                    "files":   {"type": "array", "items": {"type": "string"}},
                    "ref":     {"type": "string"},
                    "staged":  {"type": "boolean"},
                    "count":   {"type": "integer"},
                    "path":    {"type": "string"},
                },
                "required":             ["action"],
                "additionalProperties": False,
            },
            handler = self._handle_git,
        ))

        self._register(ToolSpec(
            name        = "github",
            description = (
                "Interact with GitHub: read issues, create PRs, list branches. "
                "Actions: get_issue, list_issues, comment_issue, create_pr, "
                "get_pr, list_prs, get_repo_info, get_file."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "action":       {"type": "string"},
                    "repo":         {"type": "string"},
                    "issue_number": {"type": "integer"},
                    "pr_number":    {"type": "integer"},
                    "title":        {"type": "string"},
                    "body":         {"type": "string"},
                    "branch":       {"type": "string"},
                    "base_branch":  {"type": "string"},
                    "path":         {"type": "string"},
                    "state":        {"type": "string"},
                    "comment":      {"type": "string"},
                },
                "required":             ["action", "repo"],
                "additionalProperties": False,
            },
            handler = self._handle_github,
        ))

        # Task tools
        self._register(ToolSpec(
            name        = "TaskCreate",
            description = (
                "Create a task to track a piece of work. "
                "Use at the start of multi-step tasks to track progress. "
                "Status: created → running → completed/failed/stopped."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "prompt":      {"type": "string"},
                    "description": {"type": "string"},
                },
                "required":             ["prompt"],
                "additionalProperties": False,
            },
            handler = self._handle_task_create,
        ))

        self._register(ToolSpec(
            name        = "TaskUpdate",
            description = "Update a task's status, output, or add a message.",
            schema  = {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "status":  {"type": "string",
                                "enum": ["running","blocked","completed","failed"]},
                    "output":  {"type": "string"},
                    "message": {"type": "string"},
                },
                "required":             ["task_id"],
                "additionalProperties": False,
            },
            handler = self._handle_task_update,
        ))

        self._register(ToolSpec(
            name        = "TaskGet",
            description = "Get details of a specific task by ID.",
            schema  = {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                },
                "required":             ["task_id"],
                "additionalProperties": False,
            },
            handler = self._handle_task_get,
        ))

        self._register(ToolSpec(
            name        = "TaskList",
            description = "List all tasks, optionally filtered by status.",
            schema  = {
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                },
                "additionalProperties": False,
            },
            handler = self._handle_task_list,
        ))

        self._register(ToolSpec(
            name        = "TaskStop",
            description = "Stop a running task.",
            schema  = {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                },
                "required":             ["task_id"],
                "additionalProperties": False,
            },
            handler = self._handle_task_stop,
        ))

        self._register(ToolSpec(
            name        = "TaskOutput",
            description = "Get the accumulated output and messages for a task.",
            schema  = {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                },
                "required":             ["task_id"],
                "additionalProperties": False,
            },
            handler = self._handle_task_output,
        ))

        # Notebook tool
        self._register(ToolSpec(
            name        = "NotebookEdit",
            description = (
                "Edit a Jupyter notebook cell. "
                "Actions: edit (modify cell source), insert (add new cell), read (view all cells)."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "action":      {"type": "string",
                                    "enum": ["edit", "insert", "read"]},
                    "path":        {"type": "string"},
                    "cell_index":  {"type": "integer", "minimum": 0},
                    "new_source":  {"type": "string"},
                    "cell_type":   {"type": "string",
                                    "enum": ["code", "markdown"]},
                },
                "required":             ["action", "path"],
                "additionalProperties": False,
            },
            handler = self._handle_notebook,
        ))

        # Plan mode tools — ported from Rust EnterPlanMode / ExitPlanMode
        self._register(ToolSpec(
            name        = "EnterPlanMode",
            description = (
                "Switch to plan-only mode. You can search and read the codebase "
                "but ALL write/execute tools are blocked until ExitPlanMode is called. "
                "Use this before complex tasks: explore first, plan, show the plan, "
                "then exit plan mode and execute. "
                "This ensures you fully understand before changing anything."
            ),
            schema  = {
                "type":                 "object",
                "properties":           {},
                "additionalProperties": False,
            },
            handler = self._handle_enter_plan_mode,
        ))

        self._register(ToolSpec(
            name        = "ExitPlanMode",
            description = (
                "Exit plan mode and restore execution capability. "
                "Call this after presenting your plan to the user and receiving approval. "
                "After this call, write/edit/bash tools are available again."
            ),
            schema  = {
                "type":                 "object",
                "properties":           {},
                "additionalProperties": False,
            },
            handler = self._handle_exit_plan_mode,
        ))

        # Worker tools
        _worker_id_schema = {
            "type": "object",
            "properties": {"worker_id": {"type": "string"}},
            "required": ["worker_id"],
            "additionalProperties": False,
        }

        self._register(ToolSpec(
            name        = "WorkerCreate",
            description = (
                "Spawn a parallel sub-agent to work on a task independently. "
                "Returns immediately — the worker runs in the background. "
                "Use WorkerAwaitReady to get the result when needed."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "prompt":        {"type": "string"},
                    "name":          {"type": "string"},
                    "system_prompt": {"type": "string"},
                },
                "required": ["prompt"],
                "additionalProperties": False,
            },
            handler = self._handle_worker_create,
        ))

        self._register(ToolSpec(
            name        = "WorkerSendPrompt",
            description = "Send a follow-up prompt to a finished worker.",
            schema  = {
                "type": "object",
                "properties": {
                    "worker_id": {"type": "string"},
                    "prompt":    {"type": "string"},
                },
                "required": ["worker_id", "prompt"],
                "additionalProperties": False,
            },
            handler = self._handle_worker_send_prompt,
        ))

        self._register(ToolSpec(
            name        = "WorkerGet",
            description = "Get status and details of a worker.",
            schema      = _worker_id_schema,
            handler     = self._handle_worker_get,
        ))

        self._register(ToolSpec(
            name        = "WorkerObserve",
            description = "Get the current live output of a running worker.",
            schema      = _worker_id_schema,
            handler     = self._handle_worker_observe,
        ))

        self._register(ToolSpec(
            name        = "WorkerAwaitReady",
            description = (
                "Wait for a worker to finish and return its final output. "
                "Blocks until done or timeout."
            ),
            schema  = {
                "type": "object",
                "properties": {
                    "worker_id": {"type": "string"},
                    "timeout":   {"type": "number"},
                },
                "required": ["worker_id"],
                "additionalProperties": False,
            },
            handler = self._handle_worker_await,
        ))

        self._register(ToolSpec(
            name        = "WorkerObserveCompletion",
            description = "Wait for worker to finish and return structured completion report.",
            schema      = _worker_id_schema,
            handler     = self._handle_worker_observe_completion,
        ))

        self._register(ToolSpec(
            name        = "WorkerTerminate",
            description = "Terminate a running worker.",
            schema      = _worker_id_schema,
            handler     = self._handle_worker_terminate,
        ))

        self._register(ToolSpec(
            name        = "WorkerRestart",
            description = "Restart a failed or terminated worker with its original prompt.",
            schema      = _worker_id_schema,
            handler     = self._handle_worker_restart,
        ))

    def _register(self, spec: ToolSpec) -> None:
        """Register only if not already covered by an MCP server."""
        if self._should_register(spec.name):
            self._tools[spec.name] = spec
        else:
            pass  # MCP server covers this — skip silently

    def definitions(self) -> list[ToolDefinition]:
        """Return tool definitions including plugins."""
        builtin = [
            ToolDefinition(
                name         = spec.name,
                description  = spec.description,
                input_schema = spec.schema,
            )
            for spec in self._tools.values()
        ]
        # add plugin definitions
        plugin_defs = [
            ToolDefinition(
                name         = p.name,
                description  = f"[Plugin] {p.description}",
                input_schema = p.schema,
            )
            for p in get_plugin_registry().all_plugins()
        ]
        return builtin + plugin_defs

    def execute(self, name: str, input_json: dict) -> tuple[str, bool]:
        """
        Execute a tool by name with parsed input.
        Returns (output_string, is_error).

        Rust equivalent: GlobalToolRegistry::execute() in tools/src/lib.rs
        """
        spec = self._tools.get(name)
        if not spec:
            # check plugins before giving up
            plugin = get_plugin_registry().get(name)
            if plugin:
                return self.execute_plugin(name, input_json)
            return f"Unknown tool: '{name}'. Available: {', '.join(self._tools.keys())}", True

        try:
            result = spec.handler(input_json)
            return result, False
        except Exception as e:
            return f"Tool '{name}' failed: {e}", True

    # -----------------------------------------------------------------------
    # Handlers — convert raw dict input → call function → format output
    # -----------------------------------------------------------------------

    def _handle_bash(self, inp: dict) -> str:
        """
        Direct bash execution — used ONLY when sandbox is not active.
        When sandbox IS active, core/loop.py bypasses this handler entirely
        and calls safety/sandbox.py execute_sandboxed() directly.
        This prevents any path that could skip the sandbox.
        """
        result: BashOutput = execute_bash(BashInput(
            command           = inp["command"],
            timeout_ms         = inp.get("timeout_ms"),
            description        = inp.get("description"),
            run_in_background  = inp.get("run_in_background", False),
        ))

        if result.background_pid:
            return f"Started in background. PID: {result.background_pid}"

        parts = []
        if result.stdout:
            parts.append(result.stdout)
        if result.stderr:
            parts.append(f"[stderr]\n{result.stderr}")
        if result.exit_code != 0:
            parts.append(f"[exit code: {result.exit_code}]")

        return "\n".join(parts) if parts else "(no output)"

    def _handle_read_file(self, inp: dict) -> str:
        result: ReadFileOutput = read_file(
            path   = inp["path"],
            offset = inp.get("offset"),
            limit  = inp.get("limit"),
        )
        header = (
            f"File: {result.file_path}\n"
            f"Lines {result.start_line}–{result.start_line + result.num_lines - 1}"
            f" of {result.total_lines}\n"
            f"{'─' * 40}\n"
        )
        return header + result.content

    def _handle_write_file(self, inp: dict) -> str:
        result = write_file(inp["path"], inp["content"])
        return (
            f"{'Created' if result.kind == 'create' else 'Updated'}: "
            f"{result.file_path} ({result.bytes_written:,} bytes)"
        )

    def _handle_edit_file(self, inp: dict) -> str:
        result = edit_file(
            path        = inp["path"],
            old_string  = inp["old_string"],
            new_string  = inp["new_string"],
            replace_all = inp.get("replace_all", False),
        )
        return (
            f"Edited: {result.file_path}\n"
            f"Replacements: {result.replacements}"
        )

    def _handle_grep_search(self, inp: dict) -> str:
        result: GrepSearchOutput = grep_search(
            pattern        = inp["pattern"],
            path           = inp.get("path", "."),
            case_sensitive = inp.get("case_sensitive", False),
            context_lines  = inp.get("context_lines", 2),
            include        = inp.get("include"),
            max_results    = inp.get("max_results", 100),
        )

        if not result.matches:
            return f"No matches found for pattern: {result.pattern}"

        lines = [f"Found {len(result.matches)} matches in {result.num_files} files:"]
        if result.truncated:
            lines.append("(results truncated — use a more specific pattern)")

        current_file = None
        for match in result.matches:
            if match.file != current_file:
                current_file = match.file
                lines.append(f"\n{match.file}:")
            lines.append(f"  {match.line:4d}: {match.content}")

        return "\n".join(lines)

    def _handle_glob_search(self, inp: dict) -> str:
        result: GlobSearchOutput = glob_search(
            pattern     = inp["pattern"],
            path        = inp.get("path", "."),
            max_results = inp.get("max_results", 200),
        )

        if not result.files:
            return f"No files found matching: {result.pattern}"

        lines = [f"Found {result.num_files} files matching '{result.pattern}':"]
        if result.truncated:
            lines.append("(results truncated)")
        lines.extend(f"  {f}" for f in result.files)
        return "\n".join(lines)

    def _handle_web_fetch(self, inp: dict) -> str:
        result = web_fetch(inp["url"], timeout=inp.get("timeout", 30))
        header = f"URL: {result.url}\n{'─' * 40}\n"
        suffix = "\n[content truncated]" if result.truncated else ""
        return header + result.content[:8000] + suffix

    def _handle_web_search(self, inp: dict) -> str:
        result = web_search(inp["query"], num_results=inp.get("num_results", 10))
        if not result.results:
            return f"No results for: {result.query}"
        lines = [f"Search results for '{result.query}':"]
        for i, r in enumerate(result.results, 1):
            lines.append(f"\n{i}. {r['title']}")
            if r.get("url"):
                lines.append(f"   {r['url']}")
            if r.get("body"):
                lines.append(f"   {r['body'][:200]}")
        return "\n".join(lines)

    def _handle_todo_write(self, inp: dict) -> str:
        return todo_write(inp["todos"])

    def _handle_sleep(self, inp: dict) -> str:
        return sleep_tool(inp["seconds"])

    def _handle_ask_user(self, inp: dict) -> str:
        return ask_user_question(inp["question"])

    def _handle_send_message(self, inp: dict) -> str:
        return send_user_message(inp["message"])

    def _handle_tool_search(self, inp: dict) -> str:
        return tool_search(inp["query"], self)

    def _handle_git(self, inp: dict) -> str:
        action  = inp["action"]
        cwd     = inp.get("path", ".")

        actions = {
            "status":         lambda: git_status(cwd),
            "diff":           lambda: git_diff(cwd, inp.get("staged", False)),
            "log":            lambda: git_log(cwd, inp.get("count", 10)),
            "show":           lambda: git_show(inp.get("ref", "HEAD"), cwd),
            "branch":         lambda: git_list_branches(cwd),
            "current_branch": lambda: git_current_branch(cwd),
            "remote_url":     lambda: git_remote_url(cwd),
            "create_branch":  lambda: git_create_branch(inp["branch"], cwd),
            "checkout":       lambda: git_checkout(inp["branch"], cwd),
            "add":            lambda: git_add(inp.get("files"), cwd),
            "commit":         lambda: git_commit(inp["message"], cwd),
            "push":           lambda: git_push(inp.get("branch"), cwd=cwd),
            "pull":           lambda: git_pull(cwd),
            "stash":          lambda: git_stash(inp.get("message"), cwd),
            "stash_pop":      lambda: git_stash_pop(cwd),
        }

        fn = actions.get(action)
        if not fn:
            available = ", ".join(sorted(actions.keys()))
            return f"Unknown git action '{action}'. Available: {available}"

        return fn()

    def _handle_github(self, inp: dict) -> str:
        action = inp["action"]
        repo   = inp["repo"]

        if action == "get_issue":
            issue = get_issue(repo, inp["issue_number"])
            lines = [
                f"Issue #{issue.number}: {issue.title}",
                f"State:  {issue.state}",
                f"Author: {issue.author}",
                f"URL:    {issue.url}",
                f"\n{issue.body[:2000]}",
            ]
            if issue.comments:
                lines.append(f"\nComments ({len(issue.comments)}):")
                for c in issue.comments[:5]:
                    lines.append(f"  [{c['author']}]: {c['body'][:200]}")
            return "\n".join(lines)

        elif action == "list_issues":
            issues = list_issues(repo, state=inp.get("state", "open"))
            if not issues:
                return "No issues found."
            lines = [f"Issues in {repo}:"]
            for i in issues:
                lines.append(f"  #{i['number']} {i['title']} ({i['state']})")
            return "\n".join(lines)

        elif action == "comment_issue":
            url = comment_on_issue(repo, inp["issue_number"], inp["comment"])
            return f"Comment posted: {url}"

        elif action == "create_pr":
            pr = create_pr(
                repo        = repo,
                title       = inp["title"],
                body        = inp.get("body", ""),
                head_branch = inp["branch"],
                base_branch = inp.get("base_branch", "main"),
            )
            return f"PR #{pr.number} created: {pr.url}"

        elif action == "get_pr":
            pr = get_pr(repo, inp["pr_number"])
            return json.dumps(pr, indent=2)

        elif action == "list_prs":
            prs = list_prs(repo, state=inp.get("state", "open"))
            if not prs:
                return "No pull requests found."
            lines = [f"PRs in {repo}:"]
            for p in prs:
                lines.append(f"  #{p['number']} {p['title']} ({p['branch']})")
            return "\n".join(lines)

        elif action == "get_repo_info":
            info = get_repo_info(repo)
            return json.dumps(info, indent=2)

        elif action == "get_file":
            content = get_file_content(
                repo, inp["path"], inp.get("branch", "main")
            )
            return content[:5000]

        else:
            return (
                f"Unknown github action '{action}'. "
                "Available: get_issue, list_issues, comment_issue, "
                "create_pr, get_pr, list_prs, get_repo_info, get_file"
            )

    # ── Task tool handlers ────────────────────────────────────────────────

    def _handle_task_create(self, inp: dict) -> str:
        task = get_task_registry().create(
            prompt      = inp["prompt"],
            description = inp.get("description"),
        )
        return f"Created task {task.task_id[:8]}: {task.prompt[:60]}"

    def _handle_task_update(self, inp: dict) -> str:
        task = get_task_registry().update(
            task_id = inp["task_id"],
            status  = inp.get("status"),
            output  = inp.get("output"),
            message = inp.get("message"),
        )
        if not task:
            return f"Task not found: {inp['task_id']}"
        return f"Updated task {task.task_id[:8]}: [{task.status.value}]"

    def _handle_task_get(self, inp: dict) -> str:
        task = get_task_registry().get(inp["task_id"])
        if not task:
            return f"Task not found: {inp['task_id']}"
        return task.to_summary()

    def _handle_task_list(self, inp: dict) -> str:
        return get_task_registry().format_list()

    def _handle_task_stop(self, inp: dict) -> str:
        task = get_task_registry().stop(inp["task_id"])
        if not task:
            return f"Task not found: {inp['task_id']}"
        return f"Stopped task {task.task_id[:8]}"

    def _handle_task_output(self, inp: dict) -> str:
        return get_task_registry().get_output(inp["task_id"])

    # ── Notebook handler ──────────────────────────────────────────────────

    def _handle_notebook(self, inp: dict) -> str:
        action = inp["action"]
        path   = inp["path"]

        if action == "read":
            return notebook_read(path)

        elif action == "edit":
            if "cell_index" not in inp or "new_source" not in inp:
                return "edit requires: cell_index and new_source"
            result = notebook_edit(
                path       = path,
                cell_index = inp["cell_index"],
                new_source = inp["new_source"],
                cell_type  = inp.get("cell_type", "code"),
            )
            return f"Edited cell {result.cell_index} in {result.path}"

        elif action == "insert":
            if "new_source" not in inp:
                return "insert requires: new_source"
            result = notebook_insert_cell(
                path        = path,
                after_index = inp.get("cell_index", -1),
                source      = inp["new_source"],
                cell_type   = inp.get("cell_type", "code"),
            )
            return f"Inserted cell at index {result.cell_index} in {result.path}"

        return f"Unknown notebook action: {action}"

    # ── Plugin execution (called from execute() for plugin tools) ─────────

    def execute_plugin(self, name: str, input_json: dict) -> tuple[str, bool]:
        plugin = get_plugin_registry().get(name)
        if not plugin:
            return f"Plugin not found: {name}", True
        try:
            result = plugin.execute(input_json)
            return result, False
        except Exception as e:
            return f"Plugin '{name}' failed: {e}", True

    # ── Worker handlers ───────────────────────────────────────────────────

    def _no_registry(self) -> str:
        return (
            "Worker registry not initialised. "
            "Workers require the agent to be started with main.py."
        )

    def _handle_worker_create(self, inp: dict) -> str:
        reg = get_worker_registry()
        if not reg:
            return self._no_registry()
        w = reg.create(
            prompt        = inp["prompt"],
            name          = inp.get("name"),
            system_prompt = inp.get("system_prompt"),
        )
        return (
            f"Worker created: {w.worker_id[:8]} [{w.name}]\n"
            f"Running in background. Use WorkerAwaitReady to get result."
        )

    def _handle_worker_send_prompt(self, inp: dict) -> str:
        reg = get_worker_registry()
        if not reg:
            return self._no_registry()
        return reg.send_prompt(inp["worker_id"], inp["prompt"])

    def _handle_worker_get(self, inp: dict) -> str:
        reg = get_worker_registry()
        if not reg:
            return self._no_registry()
        return reg.get(inp["worker_id"]).to_summary()

    def _handle_worker_observe(self, inp: dict) -> str:
        reg = get_worker_registry()
        if not reg:
            return self._no_registry()
        return reg.observe(inp["worker_id"])

    def _handle_worker_await(self, inp: dict) -> str:
        reg = get_worker_registry()
        if not reg:
            return self._no_registry()
        return reg.await_ready(
            inp["worker_id"],
            timeout = inp.get("timeout", 300.0),
        )

    def _handle_worker_observe_completion(self, inp: dict) -> str:
        reg = get_worker_registry()
        if not reg:
            return self._no_registry()
        return reg.observe_completion(inp["worker_id"])

    def _handle_worker_terminate(self, inp: dict) -> str:
        reg = get_worker_registry()
        if not reg:
            return self._no_registry()
        return reg.terminate(inp["worker_id"])

    def _handle_worker_restart(self, inp: dict) -> str:
        reg = get_worker_registry()
        if not reg:
            return self._no_registry()
        return reg.restart(inp["worker_id"])

    def _handle_enter_plan_mode(self, inp: dict) -> str:
        if self._loop_ref:
            return self._loop_ref.enter_plan_mode()
        return "Plan mode entered. (Note: loop reference not set — write tools may still work)"

    def _handle_exit_plan_mode(self, inp: dict) -> str:
        if self._loop_ref:
            return self._loop_ref.exit_plan_mode()
        return "Plan mode exited."
