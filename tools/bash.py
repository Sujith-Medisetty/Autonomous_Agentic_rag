"""
Bash tool — execute shell commands.
Ported from Rust: runtime/src/bash.rs

Handles subprocess spawning, timeout, background execution.
Safety validation happens in safety/bash_validator.py before this runs.
"""

import os
import subprocess
import threading
from dataclasses import dataclass


DEFAULT_TIMEOUT_MS = 120_000   # 2 minutes default (Rust uses similar)
MAX_OUTPUT_BYTES   = 1024 * 1024  # 1MB output cap


@dataclass
class BashInput:
    command: str
    timeout_ms: int | None = None
    description: str | None = None
    run_in_background: bool = False


@dataclass
class BashOutput:
    stdout:       str
    stderr:       str
    exit_code:    int
    interrupted:  bool = False
    background_pid: int | None = None


def execute_bash(input: BashInput) -> BashOutput:
    """
    Execute a shell command and return its output.
    Ported from Rust: runtime/src/bash.rs execute_bash()

    Uses sh -c to run commands exactly as Rust does:
      TokioCommand::new("sh").arg("-c").arg(command)
    """
    timeout_secs = (input.timeout_ms or DEFAULT_TIMEOUT_MS) / 1000.0

    if input.run_in_background:
        return _run_background(input.command)

    return _run_foreground(input.command, timeout_secs)


def _run_foreground(command: str, timeout_secs: float) -> BashOutput:
    """
    Run command, wait for it, capture output.
    Rust equivalent: execute_bash_async() with timeout()
    """
    try:
        result = subprocess.run(
            ["sh", "-c", command],
            capture_output = True,
            text           = True,
            timeout        = timeout_secs,
            env            = os.environ.copy(),
        )

        stdout = _cap_output(result.stdout)
        stderr = _cap_output(result.stderr)

        return BashOutput(
            stdout    = stdout,
            stderr    = stderr,
            exit_code = result.returncode,
        )

    except subprocess.TimeoutExpired as e:
        stdout = _cap_output(e.stdout.decode("utf-8", errors="replace") if e.stdout else "")
        stderr = _cap_output(e.stderr.decode("utf-8", errors="replace") if e.stderr else "")
        return BashOutput(
            stdout      = stdout,
            stderr      = stderr + f"\n[command timed out after {timeout_secs:.0f}s]",
            exit_code   = -1,
            interrupted = True,
        )

    except Exception as e:
        return BashOutput(
            stdout    = "",
            stderr    = f"Failed to execute command: {e}",
            exit_code = -1,
        )


def _run_background(command: str) -> BashOutput:
    """
    Spawn command in background, return immediately with PID.
    Rust equivalent: run_in_background branch in execute_bash()
    """
    try:
        proc = subprocess.Popen(
            ["sh", "-c", command],
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            env    = os.environ.copy(),
        )
        return BashOutput(
            stdout         = "",
            stderr         = "",
            exit_code      = 0,
            background_pid = proc.pid,
        )
    except Exception as e:
        return BashOutput(
            stdout    = "",
            stderr    = f"Failed to start background command: {e}",
            exit_code = -1,
        )


def _cap_output(text: str) -> str:
    """Cap output at MAX_OUTPUT_BYTES to avoid flooding context."""
    encoded = text.encode("utf-8")
    if len(encoded) <= MAX_OUTPUT_BYTES:
        return text
    truncated = encoded[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
    return truncated + f"\n... [output truncated at {MAX_OUTPUT_BYTES // 1024}KB]"
