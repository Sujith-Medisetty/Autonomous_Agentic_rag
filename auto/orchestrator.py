"""
Auto mode orchestrator — simplified.
Responsibilities:
  1. Receive Slack/CLI message
  2. Ask clarifying questions (Clarifier)
  3. Show plan to user (ConfirmationStrategy handles approval)
  4. Hand off to IntelligentRunner for execution

All 6-phase logic has moved to core/runner.py.
This file only handles the conversation flow before execution.
"""

import os
from dataclasses import dataclass, field
from enum import Enum

from auto.clarifier import Clarifier, ClarificationContext
from auto.confirmation import (
    ConfirmationStrategy, ConfirmationResult,
    AutoConfirmation, SlackConfirmation,
)
from core.runner import IntelligentRunner


class AutoModeState(Enum):
    INTAKE        = "intake"
    CLARIFYING    = "clarifying"
    AWAITING_EDIT = "awaiting_edit"
    IMPLEMENTING  = "implementing"
    DONE          = "done"
    FAILED        = "failed"


@dataclass
class AutoModeSession:
    """
    State for one auto mode conversation thread.
    Lives as long as the Slack thread is active.
    Clarifier state stored in context so it persists across messages.
    """
    original_message: str
    repo:             str
    workspace:        str
    state:            AutoModeState        = AutoModeState.INTAKE
    context:          ClarificationContext = None
    pr_url:           str | None           = None
    error:            str | None           = None
    # stored after runner completes so Slack bot can display them
    branch_name:      str                  = ""
    files_changed:    list                 = field(default_factory=list)
    tests_passed:     bool                 = False

    def __post_init__(self):
        if self.context is None:
            self.context = ClarificationContext(
                original_message = self.original_message,
                repo             = self.repo,
            )


class AutoOrchestrator:
    """
    Coordinates the auto mode conversation flow.
    Execution is delegated to IntelligentRunner.
    """

    def __init__(
        self,
        loop,
        notify,
        repo:      str = "",
        workspace: str = ".",
    ):
        self.loop      = loop
        self.notify    = notify
        self.repo      = repo
        self.workspace = workspace
        self.clarifier = Clarifier()

    # -----------------------------------------------------------------------
    # Slack message handler — one call per message in thread
    # -----------------------------------------------------------------------

    def handle_message(self, session: AutoModeSession, message: str) -> str:
        if session.state == AutoModeState.INTAKE:
            return self._handle_intake(session, message)
        if session.state == AutoModeState.CLARIFYING:
            return self._handle_clarification_answer(session, message)
        if session.state == AutoModeState.AWAITING_EDIT:
            return self._handle_edit_feedback(session, message)
        return "I'm not sure what state we're in. Type 'start over' to restart."

    def _handle_intake(self, session: AutoModeSession, message: str) -> str:
        session.state   = AutoModeState.CLARIFYING
        session.context = self.clarifier.extract_initial_context(message, session.context)
        self.notify("Got it. Let me look at the codebase...")
        question = self.clarifier.next_question(session.context)
        if question:
            return question
        return self._start_implementation(session)

    def _handle_clarification_answer(self, session: AutoModeSession, answer: str) -> str:
        session.context.extra_context.append(answer)
        if session.context.is_complete() or \
                session.context.questions_count >= self.clarifier.MAX_QUESTIONS:
            return self._start_implementation(session)
        question = self.clarifier.next_question(session.context)
        if question:
            return question
        return self._start_implementation(session)

    def _handle_edit_feedback(self, session: AutoModeSession, message: str) -> str:
        session.context.extra_context.append(f"Change requested: {message}")
        return self._start_implementation(session)

    def _handle_approval(self, session: AutoModeSession, message: str) -> str:
        """For Slack button handler — called when user clicks Approve."""
        msg = message.lower().strip()

        if any(w in msg for w in ["cancel", "stop", "no", "abort"]):
            session.state = AutoModeState.FAILED
            return "Cancelled. Let me know if you need anything else."

        if any(w in msg for w in ["edit", "change", "update", "modify"]):
            session.state = AutoModeState.AWAITING_EDIT
            return "What changes would you like? Describe what should be different."

        if any(w in msg for w in ["approve", "yes", "go", "ok", "lgtm", "start"]):
            return self._start_implementation(session)

        return (
            "Please reply with:\n"
            "• *approve* — start\n"
            "• *edit* — suggest changes\n"
            "• *cancel* — stop"
        )

    # -----------------------------------------------------------------------
    # Execution — hand off to IntelligentRunner
    # -----------------------------------------------------------------------

    def _start_implementation(self, session: AutoModeSession) -> str:
        """
        Hand off to IntelligentRunner with AutoConfirmation.
        The plan confirmation already happened via Slack buttons before this call.
        """
        session.state = AutoModeState.IMPLEMENTING
        self.notify("Starting implementation...")

        # AutoConfirmation because Slack user already approved
        confirmation = AutoConfirmation(notify_fn=self.notify)

        runner = IntelligentRunner(
            loop         = self.loop,
            confirmation = confirmation,
            workspace    = session.workspace,
            repo         = session.repo or self.repo,
            do_commit    = True,   # auto mode always commits + raises PR
        )

        try:
            result = runner.run(
                task    = session.original_message,
                context = session.context.to_summary(),
            )
            session.state         = AutoModeState.DONE
            session.pr_url        = result.pr_url
            session.files_changed = result.files_changed
            session.tests_passed  = result.tests_passed
            # try to get branch name from git
            try:
                from tools.git import git_current_branch
                session.branch_name = git_current_branch(cwd=session.workspace)
            except Exception:
                session.branch_name = ""

            if result.pr_url:
                return (
                    f"✅ Done!\n\n"
                    f"PR raised: {result.pr_url}\n"
                    f"Tests: {'passing ✓' if result.tests_passed else 'check manually'}\n"
                    f"Ready for review."
                )
            return f"✅ Done!\n{result.summary}"

        except Exception as e:
            session.state = AutoModeState.FAILED
            session.error = str(e)
            return f"❌ Implementation failed: {e}"

    # -----------------------------------------------------------------------
    # CLI entry point — full flow without Slack
    # -----------------------------------------------------------------------

    def run_full(
        self,
        message:  str,
        repo:     str = "",
        ask_fn    = None,
    ) -> str:
        """Run full auto mode from CLI for testing."""
        if ask_fn is None:
            ask_fn = lambda q: input(f"\n{q}\n> ").strip()

        session = AutoModeSession(
            original_message = message,
            repo             = repo or os.getenv("GITHUB_REPO", ""),
            workspace        = self.workspace,
        )

        def local_notify(msg):
            print(msg)

        self.notify = local_notify

        response = self.handle_message(session, message)
        print(response)

        while session.state == AutoModeState.CLARIFYING:
            answer   = ask_fn(response)
            response = self.handle_message(session, answer)
            print(response)

        return response
