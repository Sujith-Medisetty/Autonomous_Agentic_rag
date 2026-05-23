"""
Slack thread → agent session mapper.
Keeps one AutoModeSession per Slack thread so context persists across messages.
"""

from auto.orchestrator import AutoModeSession


class ThreadSessionStore:
    """Maps Slack thread_ts → AutoModeSession."""

    def __init__(self):
        self._sessions: dict[str, AutoModeSession] = {}

    def get(self, thread_ts: str) -> AutoModeSession | None:
        return self._sessions.get(thread_ts)

    def create(
        self,
        thread_ts: str,
        message:   str,
        repo:      str = "",
        workspace: str = ".",
    ) -> AutoModeSession:
        session = AutoModeSession(
            original_message = message,
            repo             = repo,
            workspace        = workspace,
        )
        self._sessions[thread_ts] = session
        return session

    def delete(self, thread_ts: str) -> None:
        self._sessions.pop(thread_ts, None)

    def all_active(self) -> list[AutoModeSession]:
        from auto.orchestrator import AutoModeState
        return [
            s for s in self._sessions.values()
            if s.state not in (AutoModeState.DONE, AutoModeState.FAILED)
        ]
