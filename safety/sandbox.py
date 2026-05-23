"""
Sandbox — isolate bash execution to protect the host system.
Ported from Rust: runtime/src/sandbox.rs
Our addition: Docker support (stronger than Rust's unshare).

Isolation layers (tried in order):
  1. Docker container  — strongest, cross-platform
  2. Linux unshare     — Linux only (what Rust uses)
  3. Validation only   — fallback if neither available
"""

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class SandboxMode(Enum):
    DOCKER     = "docker"      # run inside Docker container
    UNSHARE    = "unshare"     # Linux namespace isolation
    NONE       = "none"        # no isolation (validation only)


@dataclass
class SandboxStatus:
    """Current sandbox state — what's available and active."""
    mode:              SandboxMode = SandboxMode.NONE
    active:            bool        = False
    workspace:         str         = "."
    network_isolated:  bool        = False
    fallback_reason:   str         = ""
    in_container:      bool        = False


@dataclass
class SandboxResult:
    stdout:      str
    stderr:      str
    exit_code:   int
    interrupted: bool = False


# ---------------------------------------------------------------------------
# Container detection
# Ported from Rust: detect_container_environment()
# ---------------------------------------------------------------------------

def detect_container_environment() -> bool:
    """Return True if we're already running inside a container."""
    markers = [
        Path("/.dockerenv").exists(),
        Path("/run/.containerenv").exists(),
        bool(os.environ.get("container")),
        bool(os.environ.get("DOCKER")),
        bool(os.environ.get("KUBERNETES_SERVICE_HOST")),
    ]

    # check /proc/1/cgroup for container signatures
    try:
        cgroup = Path("/proc/1/cgroup").read_text()
        for needle in ["docker", "containerd", "kubepods", "podman", "libpod"]:
            if needle in cgroup:
                markers.append(True)
                break
    except OSError:
        pass

    return any(markers)


# ---------------------------------------------------------------------------
# Sandbox resolver
# Ported from Rust: resolve_sandbox_status()
# Our addition: Docker as primary method
# ---------------------------------------------------------------------------

def resolve_sandbox(
    workspace: str = ".",
    enabled: bool = True,
    network_isolated: bool = True,
) -> SandboxStatus:
    """
    Determine what sandbox mode is available and should be used.
    Tries Docker first, then unshare, then falls back to none.
    """
    in_container = detect_container_environment()

    if not enabled:
        return SandboxStatus(
            mode           = SandboxMode.NONE,
            active         = False,
            workspace      = workspace,
            in_container   = in_container,
            fallback_reason = "sandbox disabled by config",
        )

    # if already in container, no need to nest
    if in_container:
        return SandboxStatus(
            mode           = SandboxMode.NONE,
            active         = False,
            workspace      = workspace,
            in_container   = True,
            fallback_reason = "already running inside a container",
        )

    # try Docker
    if _docker_available():
        return SandboxStatus(
            mode             = SandboxMode.DOCKER,
            active           = True,
            workspace        = workspace,
            network_isolated = network_isolated,
            in_container     = False,
        )

    # try Linux unshare (what Rust uses)
    if _unshare_available():
        return SandboxStatus(
            mode             = SandboxMode.UNSHARE,
            active           = True,
            workspace        = workspace,
            network_isolated = network_isolated,
            in_container     = False,
        )

    # no isolation available
    return SandboxStatus(
        mode           = SandboxMode.NONE,
        active         = False,
        workspace      = workspace,
        in_container   = False,
        fallback_reason = "neither Docker nor unshare is available",
    )


# ---------------------------------------------------------------------------
# Execute in sandbox
# ---------------------------------------------------------------------------

def execute_sandboxed(
    command: str,
    status: SandboxStatus,
    timeout_secs: float = 120.0,
) -> SandboxResult:
    """
    Run a shell command inside the appropriate sandbox.
    Falls back to direct execution if sandbox not active.
    """
    if not status.active:
        return _run_direct(command, timeout_secs)

    if status.mode == SandboxMode.DOCKER:
        return _run_docker(command, status, timeout_secs)

    if status.mode == SandboxMode.UNSHARE:
        return _run_unshare(command, status, timeout_secs)

    return _run_direct(command, timeout_secs)


# ---------------------------------------------------------------------------
# Docker execution
# Our addition: stronger than Rust's unshare approach
# ---------------------------------------------------------------------------

DOCKER_IMAGE = "python:3.11-slim"   # default base image


def _run_docker(
    command: str,
    status: SandboxStatus,
    timeout_secs: float,
) -> SandboxResult:
    """
    Run command inside a Docker container.

    Container gets:
      /workspace  ← project folder (read-write)
      /tmp        ← temp (ephemeral)
      nothing else ← no home, no system access

    Network off by default.
    Container is removed after execution (--rm).
    """
    workspace = str(Path(status.workspace).resolve())

    docker_cmd = [
        "docker", "run",
        "--rm",                              # remove after run
        "--workdir", "/workspace",           # start in workspace
        "-v", f"{workspace}:/workspace",     # mount project
        "--memory", "512m",                  # memory limit
        "--cpus",   "1.0",                   # CPU limit
        "--pids-limit", "100",               # process limit
    ]

    if status.network_isolated:
        docker_cmd += ["--network", "none"]  # no network

    docker_cmd += [
        DOCKER_IMAGE,
        "sh", "-c", command,
    ]

    return _run_subprocess(docker_cmd, timeout_secs)


# ---------------------------------------------------------------------------
# Linux unshare execution
# Ported from Rust: build_linux_sandbox_command()
# ---------------------------------------------------------------------------

def _run_unshare(
    command: str,
    status: SandboxStatus,
    timeout_secs: float,
) -> SandboxResult:
    """
    Run command in a Linux user namespace.
    Exact port of Rust's build_linux_sandbox_command().
    """
    workspace = Path(status.workspace).resolve()

    args = [
        "unshare",
        "--user", "--map-root-user",
        "--mount", "--ipc",
        "--pid",   "--uts",
        "--fork",
    ]

    if status.network_isolated:
        args.append("--net")

    args += ["sh", "-lc", command]

    sandbox_home = str(workspace / ".sandbox-home")
    sandbox_tmp  = str(workspace / ".sandbox-tmp")

    env = os.environ.copy()
    env["HOME"]   = sandbox_home
    env["TMPDIR"] = sandbox_tmp

    return _run_subprocess(args, timeout_secs, env=env)


# ---------------------------------------------------------------------------
# Direct execution (no sandbox)
# ---------------------------------------------------------------------------

def _run_direct(command: str, timeout_secs: float) -> SandboxResult:
    """Run command directly on host. No isolation."""
    return _run_subprocess(["sh", "-c", command], timeout_secs)


# ---------------------------------------------------------------------------
# Shared subprocess runner
# ---------------------------------------------------------------------------

def _run_subprocess(
    cmd: list[str],
    timeout_secs: float,
    env: dict | None = None,
) -> SandboxResult:
    try:
        result = subprocess.run(
            cmd,
            capture_output = True,
            text           = True,
            timeout        = timeout_secs,
            env            = env or os.environ.copy(),
        )
        return SandboxResult(
            stdout    = result.stdout,
            stderr    = result.stderr,
            exit_code = result.returncode,
        )
    except subprocess.TimeoutExpired as e:
        return SandboxResult(
            stdout      = (e.stdout or b"").decode("utf-8", errors="replace"),
            stderr      = f"[timed out after {timeout_secs:.0f}s]",
            exit_code   = -1,
            interrupted = True,
        )
    except Exception as e:
        return SandboxResult(
            stdout    = "",
            stderr    = f"Failed to execute: {e}",
            exit_code = -1,
        )


# ---------------------------------------------------------------------------
# Availability checks
# ---------------------------------------------------------------------------

def _docker_available() -> bool:
    """Check if Docker is installed and daemon is running."""
    if not shutil.which("docker"):
        return False
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output = True,
            timeout        = 5,
        )
        return result.returncode == 0
    except Exception:
        return False


def _unshare_available() -> bool:
    """Check if unshare --user works on this system. Ported from Rust."""
    if not shutil.which("unshare"):
        return False
    try:
        result = subprocess.run(
            ["unshare", "--user", "--map-root-user", "true"],
            capture_output = True,
            timeout        = 5,
        )
        return result.returncode == 0
    except Exception:
        return False
