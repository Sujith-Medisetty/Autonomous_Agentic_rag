"""
Entry point — wires everything together and starts the REPL.
Ported from Rust: rusty-claude-cli/src/main.rs

Phase 2: wired in safety layer (permissions, sandbox, hooks, compaction).
"""

import argparse
import os
import sys
from pathlib import Path

# load .env first — before any other imports that read env vars
from config.env import load_env
load_env()

from api.http_client import HTTPClient
from api.providers import resolve_provider_and_model
from api.thinking import ThinkingProtocol
from config.loader import load_config
from core.compaction import CompactionConfig
from core.loop import AgentLoop
from core.session import Session
from core.token_counter import TokenCounter
from safety.bash_validator import PermissionMode
from safety.hooks import HookConfig, HookRunner
from safety.permissions import PermissionPolicy, terminal_prompter
from safety.sandbox import resolve_sandbox
from tools.registry import ToolRegistry
from mcp.server_manager import McpServerManager
from mcp.tool_bridge import McpToolBridge
from ui.render import (
    MarkdownRenderer,
    Spinner,
    format_cost_line,
    format_thinking,
    format_tool_start,
    format_tool_end,
    format_safety_block,
)
from ui.slash_commands import build_slash_commands


SYSTEM_PROMPT_BASE = """You are an autonomous coding agent. You help users read, understand, write, and fix code.

Working style:
- Always read relevant files before making changes — never assume what code looks like
- Run tests after making changes to verify correctness
- Make focused, minimal changes — don't refactor beyond what's needed
- Search the codebase before writing new code — patterns and conventions matter
- Use TodoWrite at the start of complex multi-step tasks to track progress
- Use AskUserQuestion when genuinely unclear, not when you can find the answer by searching
- Use SendUserMessage to report progress on long-running tasks
- When fixing bugs: read the failing code, understand WHY it fails, then fix the root cause
- Use WorkerCreate to run independent sub-tasks in parallel when tasks don't depend on each other

Planning approach (use for any non-trivial task):
- Call EnterPlanMode before complex tasks — this lets you explore freely without risking changes
- In plan mode: search, read all relevant files, build full understanding, write out your plan
- Present the plan clearly before calling ExitPlanMode
- After user confirms → call ExitPlanMode → then execute
- For simple one-file changes: skip plan mode, just read then fix
"""

# Tool groups with usage guidance — shown dynamically based on what's registered
TOOL_GUIDANCE = {
    # file operations
    "read_file":    "read any text file (use offset/limit for large files)",
    "write_file":   "create or fully overwrite a file",
    "edit_file":    "make precise text replacements in a file (preferred over write_file for edits)",
    "grep_search":  "search file contents by regex pattern across the codebase",
    "glob_search":  "find files by name/extension pattern (e.g. **/*.py)",

    # execution
    "bash":         "run shell commands, tests, build tools, git operations",

    # git
    "git":          "git status/diff/log/commit/push/branch — use for all git operations",
    "github":       "GitHub API: read issues, create PRs, list branches",

    # web
    "WebFetch":     "fetch and read a URL — returns clean text (use for docs, APIs, web pages)",
    "WebSearch":    "search the web for solutions, documentation, error fixes",

    # agent utilities
    "TodoWrite":    "track tasks during complex sessions — use at start of multi-step work",
    "AskUserQuestion": "ask the user a clarifying question — blocks until answered",
    "SendUserMessage": "send a progress update or result to the user",
    "Sleep":        "wait N seconds (for background processes or rate limits)",
    "ToolSearch":   "search available tools by keyword if unsure what's available",
    "EnterPlanMode": "switch to read-only exploration mode — search/read freely, no writes allowed until ExitPlanMode",
    "ExitPlanMode":  "exit plan mode and restore write/execute capability — call after presenting plan",

    # task tracking
    "TaskCreate":   "create a tracked task for a piece of work",
    "TaskUpdate":   "update task status: running → completed/failed",
    "TaskGet":      "get details of a specific task",
    "TaskList":     "list all tasks and their status",
    "TaskStop":     "stop a running task",
    "TaskOutput":   "get accumulated output from a task",

    # parallel workers
    "WorkerCreate":            "spawn a parallel sub-agent for independent work — returns immediately",
    "WorkerSendPrompt":        "send a follow-up prompt to a finished worker",
    "WorkerGet":               "check worker status",
    "WorkerObserve":           "read a worker's live output so far",
    "WorkerAwaitReady":        "wait for a worker to finish and get its result",
    "WorkerObserveCompletion": "await worker + get structured completion report",
    "WorkerTerminate":         "kill a running worker",
    "WorkerRestart":           "restart a failed worker",

    # notebooks
    "NotebookEdit": "edit Jupyter notebook cells (read/edit/insert)",
}

# MCP tool prefix guidance
MCP_TOOL_GUIDANCE = "MCP server tools are prefixed with server name (e.g. filesystem__read_file, github__create_issue). Use ToolSearch to discover available MCP tools."


def load_claude_md(workspace: str) -> str:
    """Load CLAUDE.md / .agent.md for project-specific context."""
    for name in ["CLAUDE.md", "claude.md", ".agent.md", "README.md"]:
        path = Path(workspace) / name
        if path.exists():
            try:
                content = path.read_text(encoding="utf-8")
                return f"\n\nProject context from {name}:\n{content[:4000]}"
            except OSError:
                pass
    return ""


def build_system_prompt(
    workspace: str,
    tools: "ToolRegistry | None" = None,
    mcp_bridge=None,
) -> str:
    """
    Build system prompt dynamically from actually registered tools.
    Only mentions tools that are available — avoids confusing Claude
    about tools that were deduped by MCP or not registered.
    """
    prompt = SYSTEM_PROMPT_BASE
    prompt += f"\nCurrent workspace: {workspace}\n"

    # build tool list from what's actually registered
    if tools:
        available_names = {d.name for d in tools.definitions()}

        # group tools for readability
        groups = [
            ("File operations",   ["read_file","write_file","edit_file","grep_search","glob_search"]),
            ("Execution",         ["bash"]),
            ("Version control",   ["git","github"]),
            ("Web",               ["WebFetch","WebSearch"]),
            ("Agent utilities",   ["TodoWrite","AskUserQuestion","SendUserMessage","Sleep","ToolSearch",
                                   "EnterPlanMode","ExitPlanMode"]),
            ("Task tracking",     ["TaskCreate","TaskUpdate","TaskGet","TaskList","TaskStop","TaskOutput"]),
            ("Parallel workers",  ["WorkerCreate","WorkerSendPrompt","WorkerGet","WorkerObserve",
                                   "WorkerAwaitReady","WorkerObserveCompletion","WorkerTerminate","WorkerRestart"]),
            ("Notebooks",         ["NotebookEdit"]),
        ]

        tool_lines = ["\nAvailable tools:"]
        for group_name, tool_names in groups:
            group_tools = [
                f"  - {name}: {TOOL_GUIDANCE.get(name, '')}"
                for name in tool_names
                if name in available_names
            ]
            if group_tools:
                tool_lines.append(f"\n{group_name}:")
                tool_lines.extend(group_tools)

        # add MCP tools if any
        if mcp_bridge:
            mcp_defs = mcp_bridge.get_tool_definitions()
            if mcp_defs:
                tool_lines.append(f"\nMCP servers ({len(mcp_defs)} tools):")
                # group by server
                servers: dict = {}
                for d in mcp_defs:
                    server = d.name.split("__")[0] if "__" in d.name else "mcp"
                    servers.setdefault(server, []).append(d.name)
                for server, names in servers.items():
                    tool_lines.append(f"  - {server}: {', '.join(names[:5])}"
                                      + (f" + {len(names)-5} more" if len(names) > 5 else ""))
                tool_lines.append(f"  (Use ToolSearch to find specific MCP tools)")

        prompt += "\n".join(tool_lines)
    else:
        # fallback if tools not passed yet
        prompt += "\nUse ToolSearch to discover available tools.\n"

    prompt += load_claude_md(workspace)
    return prompt


def make_display_callbacks(renderer: MarkdownRenderer):
    """Create streaming display callbacks using the renderer."""

    # accumulate full response for markdown rendering after stream ends
    _text_acc = {"text": ""}

    def on_text(chunk: str):
        _text_acc["text"] += chunk
        print(chunk, end="", flush=True)

    def on_thinking(chunk: str):
        print(format_thinking(chunk), end="", flush=True)

    def on_tool_start(name: str, inp: dict):
        cmd = (
            inp.get("command") or inp.get("path") or
            inp.get("pattern") or inp.get("query") or
            inp.get("action") or inp.get("url") or ""
        )
        print(format_tool_start(name, str(cmd)[:80]), flush=True)

    def on_tool_end(name: str, output: str, is_error: bool):
        lines   = output.strip().splitlines()
        preview = lines[0][:100] if lines else "(no output)"
        print(format_tool_end(name, preview, is_error), flush=True)

    def on_safety_block(name: str, reason: str):
        print(format_safety_block(name, reason), flush=True)

    return on_text, on_thinking, on_tool_start, on_tool_end, on_safety_block


class ReplContext:
    """Holds all state for slash commands to access."""
    def __init__(self, loop, session, tokens, slash_commands):
        self.loop           = loop
        self.session        = session
        self.tokens         = tokens
        self.slash_commands = slash_commands


def _is_complex_task(text: str) -> bool:
    """
    Auto-detect if input is a complex implementation task
    that should use IntelligentRunner (6-phase).

    Simple = questions, explanations, chat → plain run_turn
    Complex = actions on code → IntelligentRunner

    No need for user to type /run — happens automatically.
    """
    text_lower = text.lower().strip()

    # Explicit questions → always simple
    if text_lower.startswith(("what", "why", "how", "where", "when",
                               "who", "which", "is ", "are ", "does ",
                               "do ", "can ", "could ", "should ", "would ",
                               "explain", "describe", "show me", "tell me",
                               "help me understand")):
        return False

    # Short messages likely chat → simple
    if len(text.split()) < 4:
        return False

    # Strong action verbs on code → complex (use IntelligentRunner)
    complex_triggers = [
        # fix/debug
        "fix", "debug", "resolve", "repair", "patch",
        "solve", "handle the", "deal with",
        # build/create
        "build", "create", "make", "write", "generate",
        "implement", "add", "set up", "setup",
        # change/improve
        "refactor", "rewrite", "redesign", "restructure",
        "improve", "optimise", "optimize", "enhance",
        "migrate", "upgrade", "convert", "transform",
        # remove/clean
        "remove", "delete", "clean up", "cleanup",
        "replace", "rename",
        # feature work
        "add feature", "add support", "integrate",
        "connect", "wire up",
    ]

    first_words = " ".join(text_lower.split()[:4])
    return any(trigger in first_words for trigger in complex_triggers)


def run_repl(loop: AgentLoop, tokens: TokenCounter) -> None:
    """
    Full interactive REPL with auto-routing.

    Simple tasks (questions, explanations) → plain run_turn
    Complex tasks (fix, build, refactor)    → IntelligentRunner automatically

    No need to type /run — agent detects and routes.
    /run and /plan still available for manual override.

    Ported from Rust: rusty-claude-cli/src/main.rs REPL loop
    """
    import os
    renderer       = MarkdownRenderer()
    slash_commands = build_slash_commands()
    ctx            = ReplContext(loop, loop.session, tokens, slash_commands)
    slash_commands.set_context(ctx)

    print("\033[1mAgent ready.\033[0m  Type your message.\n")

    while True:
        try:
            user_input = input("\033[1m>\033[0m ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "/exit", "/quit"):
            print("Bye.")
            break

        # slash commands — explicit overrides
        if user_input.startswith("/"):
            result = slash_commands.handle(user_input)
            if result is not None:
                print(result)
            continue

        # update context
        ctx.session = loop.session

        print()

        # ── AUTO-ROUTING ─────────────────────────────────────────────────
        if _is_complex_task(user_input):
            # Complex task → IntelligentRunner with InteractiveConfirmation
            # Same 6-phase intelligence as auto mode
            # You approve the plan, runner executes, you commit when ready
            from auto.confirmation import InteractiveConfirmation
            from core.runner import IntelligentRunner

            workspace = loop.session.workspace_root or "."

            print(f"\033[2m  [using intelligent runner — 6-phase mode]\033[0m\n")

            runner = IntelligentRunner(
                loop         = loop,
                confirmation = InteractiveConfirmation(),
                workspace    = workspace,
                repo         = os.getenv("GITHUB_REPO", ""),
                do_commit    = False,   # CLI never auto-commits
            )
            try:
                result = runner.run(user_input)
                print(f"\n{format_cost_line(tokens.summary())}\n")
            except KeyboardInterrupt:
                print("\n[interrupted]")
            except Exception as e:
                print(f"\n\033[31mError: {e}\033[0m")

        else:
            # Simple task → plain run_turn (fast, direct)
            try:
                loop.run_turn(user_input)
                print(f"\n\n{format_cost_line(tokens.summary())}\n")
            except KeyboardInterrupt:
                print("\n[interrupted]")
            except Exception as e:
                print(f"\n\033[31mError: {e}\033[0m")




def main():
    parser = argparse.ArgumentParser(
        description="Autonomous coding agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--provider", "-p", default=None,
                        help="LLM provider (anthropic/openai/ollama/groq/...)")
    parser.add_argument("--model", "-m", default=None,
                        help="Model name or alias (opus/sonnet/haiku/llama3/...)")
    parser.add_argument("--thinking", action="store_true", default=None,
                        help="Enable extended thinking")
    parser.add_argument("--thinking-budget", type=int, default=None,
                        help="Token budget for thinking (default: 10000)")
    parser.add_argument("--resume", default=None,
                        help="Path to session JSONL file to resume")
    parser.add_argument("--workspace", "-w", default=None,
                        help="Workspace directory (default: current dir)")
    parser.add_argument("prompt", nargs="*",
                        help="One-shot prompt (no REPL)")

    args = parser.parse_args()

    # CLI flags override .env, .env overrides defaults
    provider  = args.provider  or os.getenv("AGENT_PROVIDER")
    model     = args.model     or os.getenv("AGENT_MODEL")
    workspace = args.workspace or os.getenv("AGENT_WORKSPACE", ".")
    thinking_on = (
        args.thinking
        if args.thinking is not None
        else os.getenv("AGENT_THINKING", "false").lower() == "true"
    )
    thinking_budget = (
        args.thinking_budget
        if args.thinking_budget is not None
        else int(os.getenv("AGENT_THINKING_BUDGET", "10000"))
    )

    # resolve provider and model
    try:
        provider, model = resolve_provider_and_model(provider, model)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    workspace = str(Path(workspace).resolve())

    # setup thinking
    thinking = ThinkingProtocol(
        enabled       = thinking_on,
        budget_tokens = thinking_budget,
    )

    # setup HTTP client
    try:
        client = HTTPClient(provider=provider, model=model, thinking=thinking)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # setup session
    if args.resume:
        try:
            session = Session.load(Path(args.resume))
            print(f"Resumed session: {args.resume} ({len(session.messages)} messages)")
        except FileNotFoundError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        session = Session(workspace_root=workspace, model=model)
        sessions_dir = Path.home() / ".agent" / "sessions"
        session.set_persistence_path(sessions_dir / f"{session.session_id}.jsonl")

    # setup token counter
    token_counter = TokenCounter(model=model)

    # load full config (merges .agent.json + env + CLI)
    cfg = load_config(workspace=workspace)

    # permission policy
    perm_mode = cfg.permission_mode
    prompter  = terminal_prompter if perm_mode == PermissionMode.PROMPT else None
    permissions = PermissionPolicy(mode=perm_mode, prompter=prompter)

    # sandbox
    sandbox = resolve_sandbox(
        workspace        = workspace,
        enabled          = cfg.sandbox.enabled,
        network_isolated = cfg.sandbox.network_isolated,
    )

    # hooks
    hook_config = HookConfig(
        pre_tool_use      = cfg.hooks.pre_tool_use,
        post_tool_use     = cfg.hooks.post_tool_use,
        post_tool_failure = cfg.hooks.post_tool_failure,
    )
    hooks = HookRunner(config=hook_config)

    # ── MCP servers ──────────────────────────────────────────────────────────
    mcp_bridge   = None
    mcp_server_names = list(cfg.mcp_servers.keys()) if cfg.mcp_servers else []

    if cfg.mcp_servers:
        print(f"\033[2mStarting {len(cfg.mcp_servers)} MCP server(s)...\033[0m")
        mcp_manager = McpServerManager(cfg.mcp_servers)
        started     = mcp_manager.start_all()
        if started:
            mcp_bridge = McpToolBridge(mcp_manager)
            total_tools = len(mcp_bridge.get_tool_definitions())
            print(f"\033[2mMCP: {len(started)} server(s) connected, {total_tools} tools available\033[0m")

    # build tool registry — skips tools already covered by MCP servers
    tools = ToolRegistry(mcp_server_names=mcp_server_names)

    # build system prompt NOW — after tools and mcp_bridge are known
    # so it accurately lists only what's actually available
    system_prompt = build_system_prompt(
        workspace  = workspace,
        tools      = tools,
        mcp_bridge = mcp_bridge,
    )

    # display callbacks — now using renderer
    renderer = MarkdownRenderer()
    on_text, on_thinking, on_tool_start, on_tool_end, on_safety_block = \
        make_display_callbacks(renderer)

    # build the agent loop (with full safety + MCP)
    loop = AgentLoop(
        session            = session,
        client             = client,
        tools              = tools,
        system_prompt      = system_prompt,
        token_counter      = token_counter,
        permission_policy  = permissions,
        sandbox_status     = sandbox,
        hook_runner        = hooks,
        compaction_config  = CompactionConfig(),
        mcp_bridge         = mcp_bridge,
        on_text            = on_text,
        on_thinking        = on_thinking if thinking_on else None,
        on_tool_start      = on_tool_start,
        on_tool_end        = on_tool_end,
        on_safety_block    = on_safety_block,
    )
    loop.max_iterations  = cfg.max_iterations
    tools._loop_ref      = loop   # plan mode tools need to toggle loop.plan_mode

    # ── Worker registry ───────────────────────────────────────────────────
    # Give workers a factory that creates isolated agent loops
    from tools.workers import WorkerRegistry, set_worker_registry

    def make_worker_loop(system_prompt=None):
        """Factory: create a fresh isolated AgentLoop for each worker."""
        from core.session import Session as _Session
        worker_session = _Session(workspace_root=workspace, model=model)
        return AgentLoop(
            session            = worker_session,
            client             = HTTPClient(provider=provider, model=model, thinking=thinking),
            tools              = ToolRegistry(mcp_server_names=mcp_server_names),
            system_prompt      = system_prompt or build_system_prompt(workspace),
            token_counter      = TokenCounter(model=model),
            permission_policy  = permissions,
            sandbox_status     = sandbox,
            mcp_bridge         = mcp_bridge,
        )

    set_worker_registry(WorkerRegistry(loop_factory=make_worker_loop))

    # status line
    sandbox_label = f"sandbox:{sandbox.mode.value}" if sandbox.active else "no-sandbox"
    print(
        f"\033[2mProvider: {provider} | Model: {model} | "
        f"Mode: {perm_mode.value} | {sandbox_label} | "
        f"Thinking: {'on' if thinking_on else 'off'} | "
        f"Session: {session.session_id[:8]}\033[0m"
    )

    # one-shot mode or REPL
    if args.prompt:
        prompt_text = " ".join(args.prompt)
        print(f"\n\033[1m>\033[0m {prompt_text}\n")
        try:
            summary = loop.run_turn(prompt_text)
            print(f"\n\n\033[2m{token_counter.summary()}\033[0m")
        except Exception as e:
            print(f"\n\033[31mError: {e}\033[0m", file=sys.stderr)
            sys.exit(1)
    else:
        run_repl(loop, token_counter)


def run_auto_mode(loop, args) -> None:
    """
    CLI entry for auto mode — no Slack needed.
    Usage: python main.py auto "login is broken on prod"
    """
    from auto.orchestrator import AutoOrchestrator

    message   = " ".join(args.prompt) if args.prompt else ""
    workspace = str(Path(args.workspace or ".").resolve())
    repo      = os.getenv("GITHUB_REPO", "")

    if not message:
        message = input("Describe the problem: ").strip()

    print(f"\n\033[1mAuto mode\033[0m — {message}\n")

    orch = AutoOrchestrator(
        loop      = loop,
        notify    = print,
        repo      = repo,
        workspace = workspace,
    )
    result = orch.run_full(message, repo=repo)
    print(f"\n{result}")


def run_slack_bot(loop, args) -> None:
    """
    Start the Slack bot.
    Usage: python main.py slack
    """
    from slack.bot import AgentSlackBot

    workspace = str(Path(args.workspace or ".").resolve())
    repo      = os.getenv("GITHUB_REPO", "")

    bot = AgentSlackBot(loop=loop, workspace=workspace, repo=repo)
    bot.start()


if __name__ == "__main__":
    main()
