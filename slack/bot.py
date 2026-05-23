"""
Slack bot — receives @mentions, runs auto mode, posts results.

Requires:
  SLACK_BOT_TOKEN      — Bot OAuth token (xoxb-...)
  SLACK_SIGNING_SECRET — For request verification
  SLACK_APP_TOKEN      — For Socket Mode (xapp-...)

Install: pip install slack-bolt

To connect to Slack:
  1. Create app at https://api.slack.com/apps
  2. Enable Socket Mode
  3. Add bot scopes: app_mentions:read, chat:write, im:history
  4. Install to workspace
  5. Copy tokens to .env
"""

import os
import threading
from pathlib import Path

from auto.orchestrator import AutoModeSession, AutoModeState, AutoOrchestrator
from slack.thread_session import ThreadSessionStore
from slack.formatter import (
    format_thinking,
    format_question,
    format_plan,
    format_implementing,
    format_pr_ready,
    format_error,
    format_cancelled,
    text_block,
)


class AgentSlackBot:
    """
    Slack bot that triggers auto mode on @mentions.

    Flow:
      @mention → intake → clarify (in thread) → plan + buttons →
      approve → implement → PR → post link
    """

    def __init__(
        self,
        loop,                    # AgentLoop
        workspace: str = ".",
        repo:      str = "",
    ):
        self.loop      = loop
        self.workspace = workspace
        self.repo      = repo or os.getenv("GITHUB_REPO", "")
        self.store     = ThreadSessionStore()
        self._app      = None    # Slack Bolt App, created in start()

    def start(self) -> None:
        """Start the Slack bot. Blocks until stopped."""
        try:
            from slack_bolt import App
            from slack_bolt.adapter.socket_mode import SocketModeHandler
        except ImportError:
            raise ImportError(
                "slack-bolt not installed. Run: pip install slack-bolt"
            )

        app = App(
            token          = os.environ["SLACK_BOT_TOKEN"],
            signing_secret = os.environ["SLACK_SIGNING_SECRET"],
        )
        self._app = app

        # handle @mentions
        @app.event("app_mention")
        def handle_mention(event, say, client):
            self._handle_mention(event, say, client)

        # handle button clicks (Approve / Edit / Cancel)
        @app.action("plan_approve")
        def handle_approve(ack, body, say, client):
            ack()
            self._handle_button(body, "approve", say, client)

        @app.action("plan_edit")
        def handle_edit(ack, body, say, client):
            ack()
            self._handle_button(body, "edit", say, client)

        @app.action("plan_cancel")
        def handle_cancel(ack, body, say, client):
            ack()
            self._handle_button(body, "cancel", say, client)

        # handle thread replies
        @app.event("message")
        def handle_message(event, say, client):
            if event.get("subtype"):
                return  # skip bot messages
            thread_ts = event.get("thread_ts")
            if thread_ts and thread_ts != event.get("ts"):
                self._handle_thread_reply(event, say, client)

        handler = SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"])
        print("⚡ Slack bot started. Waiting for @mentions...")
        handler.start()

    # -----------------------------------------------------------------------
    # Event handlers
    # -----------------------------------------------------------------------

    def _handle_mention(self, event: dict, say, client) -> None:
        """User @mentioned the bot."""
        channel   = event["channel"]
        thread_ts = event.get("thread_ts") or event["ts"]
        text      = self._clean_mention(event.get("text", ""))

        if not text:
            self._post(client, channel, thread_ts, [
                text_block("Hi! Tell me what needs fixing and I'll help.")
            ])
            return

        # check if this is continuing an existing session in any active state
        existing = self.store.get(thread_ts)
        if existing and existing.state not in (
            AutoModeState.DONE,
            AutoModeState.FAILED,
            AutoModeState.IMPLEMENTING,
        ):
            threading.Thread(
                target = self._process_message,
                args   = (existing, text, channel, thread_ts, client),
                daemon = True,
            ).start()
            return

        # new session
        session = self.store.create(
            thread_ts = thread_ts,
            message   = text,
            repo      = self.repo,
            workspace = self.workspace,
        )

        self._post(client, channel, thread_ts, format_thinking(
            "Got it! Let me look at the codebase..."
        ))

        threading.Thread(
            target = self._process_message,
            args   = (session, text, channel, thread_ts, client),
            daemon = True,
        ).start()

    def _handle_thread_reply(self, event: dict, say, client) -> None:
        """User replied in an existing auto mode thread."""
        channel   = event["channel"]
        thread_ts = event.get("thread_ts")
        text      = event.get("text", "").strip()

        if not thread_ts or not text:
            return

        session = self.store.get(thread_ts)
        if not session:
            return  # not our thread

        threading.Thread(
            target = self._process_message,
            args   = (session, text, channel, thread_ts, client),
            daemon = True,
        ).start()

    def _handle_button(self, body: dict, action: str, say, client) -> None:
        """User clicked Approve / Edit / Cancel button."""
        channel   = body["channel"]["id"]
        thread_ts = body["message"].get("thread_ts") or body["container"]["message_ts"]

        session = self.store.get(thread_ts)
        if not session:
            return

        threading.Thread(
            target = self._process_message,
            args   = (session, action, channel, thread_ts, client),
            daemon = True,
        ).start()

    # -----------------------------------------------------------------------
    # Core processing
    # -----------------------------------------------------------------------

    def _process_message(
        self,
        session:   AutoModeSession,
        message:   str,
        channel:   str,
        thread_ts: str,
        client,
    ) -> None:
        """Process one message through the orchestrator."""

        def notify(msg: str):
            self._post(client, channel, thread_ts, format_thinking(msg))

        orchestrator = AutoOrchestrator(
            loop      = self.loop,
            notify    = notify,
            repo      = self.repo,
            workspace = self.workspace,
        )

        response = orchestrator.handle_message(session, message)

        # format response based on state
        if session.state in (AutoModeState.CLARIFYING, AutoModeState.AWAITING_EDIT):
            blocks = format_question(response)

        elif session.state == AutoModeState.IMPLEMENTING:
            blocks = format_implementing(session.branch_name or "working...")

        elif session.state == AutoModeState.DONE:
            blocks = format_pr_ready(
                pr_url  = session.pr_url or "",
                branch  = session.branch_name,
                files   = session.files_changed,
            )
            self.store.delete(thread_ts)

        elif session.state == AutoModeState.FAILED:
            blocks = format_error(session.error or response)
            self.store.delete(thread_ts)

        else:
            blocks = [text_block(response)]

        self._post(client, channel, thread_ts, blocks)

    # -----------------------------------------------------------------------
    # Slack helpers
    # -----------------------------------------------------------------------

    def _post(
        self,
        client,
        channel:   str,
        thread_ts: str,
        blocks:    list[dict],
    ) -> None:
        """Post blocks to a Slack thread."""
        try:
            client.chat_postMessage(
                channel   = channel,
                thread_ts = thread_ts,
                blocks    = blocks,
                text      = "Agent update",   # fallback for notifications
            )
        except Exception as e:
            print(f"Slack post failed: {e}")

    def _clean_mention(self, text: str) -> str:
        """Remove @mention prefix from message text."""
        import re
        return re.sub(r"<@[A-Z0-9]+>", "", text).strip()
