"""
Multi-agent worker system — parallel agent orchestration.
Ported from Rust: runtime/src/worker_boot.rs

Rust spawns workers as separate terminal processes.
We spawn workers as threads — each with its own AgentLoop,
session, and tool set. Cleaner and more Pythonic.

Tools exposed:
  WorkerCreate        — spawn a parallel agent
  WorkerSendPrompt    — send work to a worker
  WorkerGet           — check worker status
  WorkerObserve       — get live output so far
  WorkerAwaitReady    — block until worker finishes
  WorkerTerminate     — kill a worker
  WorkerRestart       — restart a failed worker
  WorkerObserveCompletion — wait + get final result
"""

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class WorkerStatus(Enum):
    """Ported from Rust: worker_boot.rs WorkerStatus"""
    SPAWNING   = "spawning"
    READY      = "ready"
    RUNNING    = "running"
    FINISHED   = "finished"
    FAILED     = "failed"
    TERMINATED = "terminated"


@dataclass
class WorkerMessage:
    role:    str
    content: str
    ts:      float = field(default_factory=time.time)


@dataclass
class Worker:
    """One parallel sub-agent with its own loop."""
    worker_id:     str
    name:          str
    status:        WorkerStatus
    created_at:    float
    prompt:        str
    messages:      list[WorkerMessage]  = field(default_factory=list)
    output:        str                  = ""
    error:         str | None           = None
    _thread:       Any                  = field(default=None, repr=False)
    _result_queue: Any                  = field(default=None, repr=False)
    _output_lock:  Any                  = field(
                       default_factory=threading.Lock, repr=False
                   )

    def append_output(self, chunk: str) -> None:
        with self._output_lock:
            self.output += chunk

    def to_summary(self) -> str:
        return (
            f"Worker {self.worker_id[:8]} [{self.name}] "
            f"— {self.status.value}\n"
            f"  Task: {self.prompt[:80]}"
            + (f"\n  Output: {self.output[:300]}" if self.output else "")
            + (f"\n  Error:  {self.error}"         if self.error  else "")
        )


class WorkerRegistry:
    """
    Manages all active workers.
    Ported from Rust: worker_boot.rs WorkerRegistry

    Key improvement over our old tools/agent.py:
      - true parallel execution (all workers run simultaneously)
      - parent can monitor ALL workers at once
      - workers share the same process but have isolated state
      - run_parallel() dispatches N tasks and collects results in order
    """

    def __init__(self, loop_factory):
        """
        loop_factory: callable(system_prompt=None) -> AgentLoop
        Creates a fresh isolated agent loop for each worker.
        Passed in from main.py so workers have full tool access.
        """
        self.loop_factory  = loop_factory
        self._workers: dict[str, Worker] = {}
        self._lock         = threading.Lock()

    # -----------------------------------------------------------------------
    # WorkerCreate
    # -----------------------------------------------------------------------

    def create(
        self,
        prompt:        str,
        name:          str | None  = None,
        system_prompt: str | None  = None,
    ) -> Worker:
        """
        Spawn a new worker. Returns immediately — runs in background.
        Ported from Rust: WorkerRegistry::spawn()
        """
        worker_id = str(uuid.uuid4())
        name      = name or f"worker-{worker_id[:6]}"

        worker = Worker(
            worker_id     = worker_id,
            name          = name,
            status        = WorkerStatus.SPAWNING,
            created_at    = time.time(),
            prompt        = prompt,
            _result_queue = queue.Queue(),
        )

        with self._lock:
            self._workers[worker_id] = worker

        thread = threading.Thread(
            target = self._run,
            args   = (worker, prompt, system_prompt),
            daemon = True,
            name   = f"worker-{name}",
        )
        worker._thread = thread
        worker.status  = WorkerStatus.READY
        thread.start()

        return worker

    def _run(
        self,
        worker:        Worker,
        prompt:        str,
        system_prompt: str | None,
    ) -> None:
        """Worker thread body."""
        worker.status = WorkerStatus.RUNNING
        worker.messages.append(WorkerMessage("user", prompt))

        try:
            loop = self.loop_factory(system_prompt=system_prompt)

            # wire live streaming into worker output
            def on_text(chunk: str):
                worker.append_output(chunk)

            loop.on_text = on_text

            result        = loop.run_turn(prompt)
            worker.output = result.text
            worker.status = WorkerStatus.FINISHED
            worker.messages.append(WorkerMessage("agent", result.text))
            worker._result_queue.put(("ok", result.text))

        except Exception as e:
            worker.status = WorkerStatus.FAILED
            worker.error  = str(e)
            worker.messages.append(WorkerMessage("system", f"Error: {e}"))
            worker._result_queue.put(("error", str(e)))

    # -----------------------------------------------------------------------
    # WorkerSendPrompt
    # -----------------------------------------------------------------------

    def send_prompt(self, worker_id: str, prompt: str) -> str:
        """Send a follow-up prompt to a finished worker."""
        worker = self._get(worker_id)

        if worker.status == WorkerStatus.RUNNING:
            return f"Worker {worker_id[:8]} is still running — wait for it first."

        if worker.status in (WorkerStatus.FINISHED, WorkerStatus.READY,
                              WorkerStatus.FAILED):
            worker.status        = WorkerStatus.RUNNING
            worker._result_queue = queue.Queue()
            t = threading.Thread(
                target = self._run, args = (worker, prompt, None), daemon = True
            )
            worker._thread = t
            t.start()
            return f"Prompt sent to worker {worker_id[:8]}"

        return f"Worker {worker_id[:8]} is {worker.status.value} — cannot send prompt"

    # -----------------------------------------------------------------------
    # WorkerGet / list
    # -----------------------------------------------------------------------

    def get(self, worker_id: str) -> Worker:
        return self._get(worker_id)

    def list_all(self) -> list[Worker]:
        with self._lock:
            return list(self._workers.values())

    # -----------------------------------------------------------------------
    # WorkerObserve — live output
    # -----------------------------------------------------------------------

    def observe(self, worker_id: str) -> str:
        return self._get(worker_id).to_summary()

    # -----------------------------------------------------------------------
    # WorkerAwaitReady — block until done
    # -----------------------------------------------------------------------

    def await_ready(self, worker_id: str, timeout: float = 300.0) -> str:
        """
        Wait for worker to finish. Returns final output.
        Ported from Rust: WorkerRegistry::await_ready()
        """
        worker = self._get(worker_id)

        if worker.status == WorkerStatus.FINISHED:
            return worker.output
        if worker.status == WorkerStatus.FAILED:
            return f"Worker failed: {worker.error}"

        try:
            status, result = worker._result_queue.get(timeout=timeout)
            return result if status == "ok" else f"Worker failed: {result}"
        except queue.Empty:
            return (
                f"Timed out after {timeout}s.\n"
                f"Current output: {worker.output[:500]}"
            )

    # -----------------------------------------------------------------------
    # WorkerObserveCompletion — await + return structured result
    # -----------------------------------------------------------------------

    def observe_completion(self, worker_id: str, timeout: float = 300.0) -> str:
        worker = self._get(worker_id)
        result = self.await_ready(worker_id, timeout)
        return (
            f"Worker {worker_id[:8]} [{worker.name}] — {worker.status.value}\n"
            f"Output:\n{result}"
        )

    # -----------------------------------------------------------------------
    # WorkerTerminate
    # -----------------------------------------------------------------------

    def terminate(self, worker_id: str) -> str:
        worker = self._get(worker_id)
        worker.status = WorkerStatus.TERMINATED
        return f"Worker {worker_id[:8]} terminated"

    # -----------------------------------------------------------------------
    # WorkerRestart
    # -----------------------------------------------------------------------

    def restart(self, worker_id: str) -> str:
        worker = self._get(worker_id)
        if worker.status == WorkerStatus.RUNNING:
            return f"Worker {worker_id[:8]} is still running — terminate first"

        worker.status        = WorkerStatus.SPAWNING
        worker.output        = ""
        worker.error         = None
        worker.messages      = []
        worker._result_queue = queue.Queue()

        t = threading.Thread(
            target = self._run,
            args   = (worker, worker.prompt, None),
            daemon = True,
        )
        worker._thread = t
        worker.status  = WorkerStatus.RUNNING
        t.start()
        return f"Worker {worker_id[:8]} restarted"

    # -----------------------------------------------------------------------
    # Parallel dispatch — THE key feature
    # -----------------------------------------------------------------------

    def run_parallel(
        self,
        tasks:   list[str],
        timeout: float = 300.0,
    ) -> list[str]:
        """
        Spawn N workers simultaneously, wait for ALL to finish,
        return results in the same order as tasks.

        This is proper parallel execution — all agents run at the same time.
        Old tools/agent.py ran one at a time (sequential).
        """
        # spawn all workers at once
        workers = [self.create(task) for task in tasks]

        # collect results in order (each await_ready blocks until that one finishes)
        return [self.await_ready(w.worker_id, timeout) for w in workers]

    # -----------------------------------------------------------------------
    # Status display
    # -----------------------------------------------------------------------

    def format_status(self) -> str:
        workers = self.list_all()
        if not workers:
            return "No workers."
        icons = {
            WorkerStatus.SPAWNING:   "🔄",
            WorkerStatus.READY:      "⏳",
            WorkerStatus.RUNNING:    "⚡",
            WorkerStatus.FINISHED:   "✅",
            WorkerStatus.FAILED:     "❌",
            WorkerStatus.TERMINATED: "🛑",
        }
        lines = [f"Workers ({len(workers)}):"]
        for w in workers:
            elapsed = f"{time.time() - w.created_at:.0f}s"
            lines.append(
                f"  {icons.get(w.status,'?')} {w.worker_id[:8]} "
                f"[{w.name}] {w.status.value} ({elapsed})"
            )
            lines.append(f"     {w.prompt[:70]}")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Internal
    # -----------------------------------------------------------------------

    def _get(self, worker_id: str) -> Worker:
        with self._lock:
            w = self._workers.get(worker_id)
            if not w:
                matches = [v for k, v in self._workers.items()
                           if k.startswith(worker_id)]
                if len(matches) == 1:
                    return matches[0]
                raise KeyError(f"Worker not found: {worker_id}")
            return w


# Global registry set up by main.py
_global_registry: WorkerRegistry | None = None


def get_worker_registry() -> WorkerRegistry | None:
    return _global_registry


def set_worker_registry(reg: WorkerRegistry) -> None:
    global _global_registry
    _global_registry = reg
