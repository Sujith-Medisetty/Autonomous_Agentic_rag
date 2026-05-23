"""
Task registry — in-memory task tracking for the agent.
Ported from Rust: runtime/src/task_registry.rs

Claude uses these tools to break complex work into tracked tasks,
monitor progress, and coordinate multi-step operations.
"""

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class TaskStatus(Enum):
    """Ported from Rust: task_registry.rs TaskStatus"""
    CREATED   = "created"
    RUNNING   = "running"
    BLOCKED   = "blocked"
    COMPLETED = "completed"
    FAILED    = "failed"
    STOPPED   = "stopped"


@dataclass
class TaskMessage:
    role:       str
    content:    str
    created_at: int = field(default_factory=lambda: int(time.time() * 1000))


@dataclass
class Task:
    """
    One tracked task.
    Ported from Rust: task_registry.rs Task
    """
    task_id:     str
    prompt:      str
    description: str | None
    status:      TaskStatus
    created_at:  int
    updated_at:  int
    messages:    list[TaskMessage] = field(default_factory=list)
    output:      str               = ""

    def to_summary(self) -> str:
        return (
            f"Task {self.task_id[:8]}: [{self.status.value}]\n"
            f"  {self.prompt[:100]}"
            + (f"\n  Output: {self.output[:200]}" if self.output else "")
        )


class TaskRegistry:
    """
    In-memory task registry.
    Ported from Rust: runtime/src/task_registry.rs TaskRegistry

    Claude uses this to track multi-step work:
    1. Create tasks for each step
    2. Update status as work progresses
    3. Record output when done
    """

    def __init__(self):
        self._tasks: dict[str, Task] = {}

    def create(self, prompt: str, description: str | None = None) -> Task:
        """Create a new task. Ported from Rust: TaskRegistry::create()"""
        now  = int(time.time() * 1000)
        task = Task(
            task_id     = str(uuid.uuid4()),
            prompt      = prompt,
            description = description,
            status      = TaskStatus.CREATED,
            created_at  = now,
            updated_at  = now,
        )
        self._tasks[task.task_id] = task
        return task

    def get(self, task_id: str) -> Task | None:
        """Get a task by ID or prefix match."""
        if task_id in self._tasks:
            return self._tasks[task_id]
        # allow short ID prefix match
        matches = [t for tid, t in self._tasks.items() if tid.startswith(task_id)]
        return matches[0] if len(matches) == 1 else None

    def list(self, status: str | None = None) -> list[Task]:
        """List tasks, optionally filtered by status."""
        tasks = list(self._tasks.values())
        if status:
            try:
                s = TaskStatus(status)
                tasks = [t for t in tasks if t.status == s]
            except ValueError:
                pass
        return sorted(tasks, key=lambda t: t.created_at)

    def update(
        self,
        task_id:    str,
        status:     str | None = None,
        output:     str | None = None,
        message:    str | None = None,
    ) -> Task | None:
        """Update a task's status and/or output."""
        task = self.get(task_id)
        if not task:
            return None

        task.updated_at = int(time.time() * 1000)

        if status:
            try:
                task.status = TaskStatus(status)
            except ValueError:
                pass

        if output is not None:
            task.output = output

        if message:
            task.messages.append(TaskMessage(role="agent", content=message))

        return task

    def stop(self, task_id: str) -> Task | None:
        """Stop a running task."""
        task = self.get(task_id)
        if task and task.status in (TaskStatus.CREATED, TaskStatus.RUNNING):
            task.status     = TaskStatus.STOPPED
            task.updated_at = int(time.time() * 1000)
        return task

    def get_output(self, task_id: str) -> str:
        """Get accumulated output for a task."""
        task = self.get(task_id)
        if not task:
            return f"Task not found: {task_id}"
        parts = [f"Task: {task.prompt[:80]}", f"Status: {task.status.value}"]
        if task.output:
            parts.append(f"Output:\n{task.output}")
        if task.messages:
            parts.append("Messages:")
            for m in task.messages[-5:]:
                parts.append(f"  [{m.role}] {m.content[:200]}")
        return "\n".join(parts)

    def format_list(self) -> str:
        tasks = self.list()
        if not tasks:
            return "No tasks."
        icons = {
            TaskStatus.CREATED:   "⬜",
            TaskStatus.RUNNING:   "🔄",
            TaskStatus.BLOCKED:   "⏸️",
            TaskStatus.COMPLETED: "✅",
            TaskStatus.FAILED:    "❌",
            TaskStatus.STOPPED:   "🛑",
        }
        lines = [f"Tasks ({len(tasks)}):"]
        for t in tasks:
            icon = icons.get(t.status, "?")
            lines.append(f"  {icon} {t.task_id[:8]} {t.prompt[:60]}")
        return "\n".join(lines)


# Global registry — shared across the session
_global_registry: TaskRegistry | None = None


def get_registry() -> TaskRegistry:
    global _global_registry
    if _global_registry is None:
        _global_registry = TaskRegistry()
    return _global_registry


def reset_registry() -> None:
    global _global_registry
    _global_registry = TaskRegistry()
