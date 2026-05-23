"""
Confirmation strategies — the ONLY difference between CLI, Auto, and Slack modes.
Ported concept from Rust: permissions.rs PermissionPrompter trait.

All modes run the same IntelligentRunner.
This controls who approves at the plan decision point.
"""

from dataclasses import dataclass
from typing import Callable


@dataclass
class ConfirmationResult:
    approved: bool
    feedback: str = ""   # edit request if not approved


class ConfirmationStrategy:
    def confirm(self, title: str, content: str) -> ConfirmationResult:
        raise NotImplementedError

    def notify(self, message: str) -> None:
        pass


class InteractiveConfirmation(ConfirmationStrategy):
    """CLI mode — shows plan in terminal, waits for user input."""

    def confirm(self, title: str, content: str) -> ConfirmationResult:
        print(f"\n\033[1m{'─' * 60}\n{title}\n{'─' * 60}\033[0m")
        print(content)
        print(f"\033[2m{'─' * 60}\033[0m\n")

        while True:
            try:
                raw = input(
                    "  \033[33m▶\033[0m  "
                    "\033[32my\033[0m approve  "
                    "\033[33me\033[0m edit  "
                    "\033[31mn\033[0m cancel  → "
                ).strip().lower()
            except (KeyboardInterrupt, EOFError):
                print()
                return ConfirmationResult(approved=False, feedback="cancelled")

            if raw in ("y", "yes", "ok", "go", "approve", "lgtm", ""):
                return ConfirmationResult(approved=True)
            if raw in ("n", "no", "cancel", "abort"):
                return ConfirmationResult(approved=False, feedback="cancelled")
            # anything else treated as edit feedback
            feedback = raw
            if raw in ("e", "edit", "change"):
                try:
                    feedback = input("  What should be different? → ").strip()
                except (KeyboardInterrupt, EOFError):
                    feedback = ""
            return ConfirmationResult(approved=False, feedback=feedback)

    def notify(self, message: str) -> None:
        print(f"\033[2m  {message}\033[0m")


class AutoConfirmation(ConfirmationStrategy):
    """Auto mode — always approves. No human in the loop."""

    def __init__(self, notify_fn: Callable[[str], None] | None = None):
        self._notify = notify_fn or print

    def confirm(self, title: str, content: str) -> ConfirmationResult:
        self._notify(f"Auto-approved: {title}")
        return ConfirmationResult(approved=True)

    def notify(self, message: str) -> None:
        self._notify(message)


class SlackConfirmation(ConfirmationStrategy):
    """
    Slack mode — sends plan to thread with buttons, waits for click.
    Used for the plan approval stage. After approval, AutoConfirmation takes over.
    """

    def __init__(
        self,
        notify_fn: Callable[[str], None],
        wait_fn:   Callable[[], ConfirmationResult],
    ):
        self._notify_fn = notify_fn
        self._wait_fn   = wait_fn

    def confirm(self, title: str, content: str) -> ConfirmationResult:
        self._notify_fn(f"*{title}*\n\n{content}")
        return self._wait_fn()

    def notify(self, message: str) -> None:
        self._notify_fn(message)
