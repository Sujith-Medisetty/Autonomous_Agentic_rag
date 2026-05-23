"""
IntelligentRunner — the shared 6-phase implementation engine.
Used by BOTH CLI mode and Auto/Slack mode. Same logic, different confirmation.

Ported from Rust: conversation.rs ConversationRuntime (core loop)
                  worker_boot.rs WorkerRegistry (parallel agents)
                  lane_events.rs ship events (commit/PR flow)

Phase 1: Deep understanding  (explore only, no changes)
Phase 2: Root cause          (verify, no changes)
         → PLAN GENERATED
         → confirmation.confirm(plan)  ← only fork between modes
Phase 3: Implement           (single agent or parallel workers)
Phase 4: Verify + fix        (up to 4 rounds)
Phase 5: Self-review         (re-read diff, catch accidents)
Phase 6: Commit + PR         (AUTO MODE ONLY — CLI stops at Phase 5)
"""

import re
from dataclasses import dataclass, field

from auto.confirmation import ConfirmationStrategy, ConfirmationResult


@dataclass
class RunnerResult:
    success:       bool
    summary:       str
    files_changed: list[str] = field(default_factory=list)
    tests_passed:  bool      = False
    pr_url:        str | None = None
    error:         str | None = None


class IntelligentRunner:
    """
    Shared implementation engine for CLI and Auto/Slack modes.

    Constructor args:
      loop         — AgentLoop (the core agentic loop)
      confirmation — ConfirmationStrategy (Interactive/Auto/Slack)
      workspace    — working directory path
      repo         — GitHub repo "owner/repo" (for PR creation)
      do_commit    — True for auto mode, False for CLI mode
    """

    MAX_FIX_ROUNDS   = 4
    MAX_PLAN_RETRIES = 3

    def __init__(
        self,
        loop,
        confirmation: ConfirmationStrategy,
        workspace:    str  = ".",
        repo:         str  = "",
        do_commit:    bool = False,
    ):
        self.loop         = loop
        self.confirmation = confirmation
        self.workspace    = workspace
        self.repo         = repo
        self.do_commit    = do_commit

    # -----------------------------------------------------------------------
    # Main entry point
    # -----------------------------------------------------------------------

    def run(self, task: str, context: str = "") -> RunnerResult:
        """
        Run the full intelligent flow for a task.
        Works for both existing project edits and new project creation.
        """
        full_task = f"{task}\n\n{context}".strip() if context else task
        notify    = self.confirmation.notify

        # ── Phase 1: Deep Understanding ──────────────────────────────────
        notify("Phase 1: Building deep understanding...")
        try:
            self.loop.run_turn(self._prompt_understand(full_task))
        except Exception as e:
            return RunnerResult(success=False, error=f"Understanding phase failed: {e}")

        # ── Phase 2: Root Cause / Structure ──────────────────────────────
        notify("Phase 2: Verifying root cause / structure...")
        try:
            root_result = self.loop.run_turn(self._prompt_root_cause(full_task))
            root_summary = root_result.text
        except Exception as e:
            root_summary = "Could not verify — proceeding with plan."

        # ── Plan Generation + Approval ───────────────────────────────────
        notify("Generating plan...")
        plan_text = self._generate_plan(full_task, root_summary)

        for attempt in range(self.MAX_PLAN_RETRIES):
            result = self.confirmation.confirm("Implementation Plan", plan_text)

            if result.approved:
                break

            if result.feedback in ("", "cancelled"):
                return RunnerResult(success=False, summary="Cancelled by user.")

            # user wants changes — regenerate with feedback
            notify(f"Revising plan based on: {result.feedback}")
            plan_text = self._revise_plan(full_task, plan_text, result.feedback)
        else:
            return RunnerResult(success=False, summary="Plan not approved after revisions.")

        # ── Phase 3: Implement (single or parallel) ───────────────────────
        notify("Phase 3: Implementing...")
        try:
            impl_summary = self._phase_implement(full_task, root_summary, plan_text)
        except Exception as e:
            return RunnerResult(success=False, error=f"Implementation failed: {e}")

        # ── Phase 4: Verify + Fix ─────────────────────────────────────────
        notify("Phase 4: Verifying...")
        tests_passed = self._phase_verify_and_fix(full_task)

        # ── Phase 5: Self-Review ─────────────────────────────────────────
        notify("Phase 5: Self-review...")
        files_changed = self._phase_self_review(full_task)

        # ── Phase 6: Commit + PR (AUTO MODE ONLY) ────────────────────────
        if self.do_commit:
            notify("Phase 6: Committing and raising PR...")
            pr_url = self._phase_commit_and_pr(full_task, tests_passed, impl_summary)
            return RunnerResult(
                success       = True,
                summary       = f"Done. PR: {pr_url}" if pr_url else "Done. Changes committed.",
                files_changed = files_changed,
                tests_passed  = tests_passed,
                pr_url        = pr_url,
            )

        # CLI mode — stop here, show summary
        summary = self._build_cli_summary(files_changed, tests_passed)
        notify(summary)
        return RunnerResult(
            success       = True,
            summary       = summary,
            files_changed = files_changed,
            tests_passed  = tests_passed,
        )

    # -----------------------------------------------------------------------
    # Plan generation
    # -----------------------------------------------------------------------

    def _generate_plan(self, task: str, root_summary: str) -> str:
        try:
            result = self.loop.run_turn(self._prompt_generate_plan(task, root_summary))
            return result.text
        except Exception:
            return f"Plan for: {task}\n(Could not auto-generate — proceeding with task)"

    def _revise_plan(self, task: str, current_plan: str, feedback: str) -> str:
        try:
            result = self.loop.run_turn(
                f"Revise this plan based on the feedback.\n\n"
                f"Current plan:\n{current_plan}\n\n"
                f"Feedback: {feedback}\n\n"
                f"Task: {task}\n\n"
                f"Generate a revised plan that addresses the feedback."
            )
            return result.text
        except Exception:
            return current_plan

    # -----------------------------------------------------------------------
    # Phase 3: Implement — single agent or parallel workers
    # -----------------------------------------------------------------------

    def _phase_implement(
        self, task: str, root_summary: str, plan_text: str
    ) -> str:
        """
        Detect if task can be parallelised.
        If yes → spawn workers (WorkerCreate from tools/workers.py).
        If no  → single agent implements step by step.
        """
        # ask Claude if this can be parallelised
        parallel_check = self._check_parallel_opportunity(plan_text)

        if parallel_check["can_parallel"] and len(parallel_check["subtasks"]) > 1:
            return self._implement_parallel(
                parallel_check["subtasks"], root_summary
            )

        # single agent — step by step
        result = self.loop.run_turn(
            self._prompt_implement(task, root_summary, plan_text)
        )
        return result.text

    def _check_parallel_opportunity(self, plan_text: str) -> dict:
        """
        Ask Claude if the plan has truly independent sub-tasks.
        Only parallelise when tasks have zero dependencies on each other.
        """
        try:
            check = self.loop.run_turn(
                f"Analyse this plan for parallel execution opportunities.\n\n"
                f"{plan_text}\n\n"
                f"Answer with EXACTLY this format:\n"
                f"PARALLEL: yes/no\n"
                f"REASON: one line why\n"
                f"SUBTASKS:\n"
                f"- subtask 1 description\n"
                f"- subtask 2 description\n"
                f"(only if PARALLEL is yes and subtasks are truly independent)"
            )

            text = check.text
            can_parallel = "parallel: yes" in text.lower()
            subtasks = []

            if can_parallel:
                for line in text.splitlines():
                    line = line.strip()
                    if line.startswith("- ") and len(line) > 3:
                        subtasks.append(line[2:].strip())

            return {"can_parallel": can_parallel and len(subtasks) > 1, "subtasks": subtasks}

        except Exception:
            return {"can_parallel": False, "subtasks": []}

    def _implement_parallel(self, subtasks: list[str], root_summary: str) -> str:
        """
        Spawn workers for each independent subtask.
        Wait for all, return combined summary.
        Ported from Rust: worker_boot.rs WorkerRegistry.run_parallel()
        """
        from tools.workers import get_worker_registry

        reg = get_worker_registry()
        if not reg:
            # no worker registry — fall back to sequential
            self.confirmation.notify("Worker registry not available — running sequentially")
            results = []
            for subtask in subtasks:
                r = self.loop.run_turn(
                    f"Implement ONLY this specific subtask:\n{subtask}\n\n"
                    f"Context: {root_summary[:300]}\n\n"
                    f"Do NOT implement other parts of the plan."
                )
                results.append(r.text)
            return "\n".join(results)

        self.confirmation.notify(
            f"Spawning {len(subtasks)} parallel workers for independent subtasks..."
        )

        workers = []
        for i, subtask in enumerate(subtasks, 1):
            prompt = (
                f"You are worker {i}/{len(subtasks)}. Implement ONLY this specific subtask:\n\n"
                f"{subtask}\n\n"
                f"Context from analysis:\n{root_summary[:300]}\n\n"
                f"Do NOT implement other subtasks. Stay focused on your scope.\n"
                f"Read relevant files first, then implement, then verify your changes compile/run."
            )
            output, is_error = self.loop.tools.execute(
                "WorkerCreate", {"prompt": prompt, "name": f"worker-{i}"}
            )
            if not is_error and output:
                worker_id = output.split()[2] if len(output.split()) > 2 else ""
                if worker_id:
                    workers.append(worker_id)
                    self.confirmation.notify(f"  Worker {i} spawned: {subtask[:60]}")

        # wait for all workers
        results = []
        for i, worker_id in enumerate(workers, 1):
            self.confirmation.notify(f"  Waiting for worker {i}...")
            output, _ = self.loop.tools.execute(
                "WorkerAwaitReady", {"worker_id": worker_id, "timeout": 600.0}
            )
            results.append(output)
            self.confirmation.notify(f"  Worker {i} done ✓")

        return "\n\n".join(results)

    # -----------------------------------------------------------------------
    # Phase 4: Verify + fix
    # -----------------------------------------------------------------------

    def _phase_verify_and_fix(self, task: str) -> bool:
        """Run tests, fix failures, return whether tests pass."""
        # get test command from loop's session context
        test_cmd = self._detect_test_command()

        if not test_cmd:
            # no tests — do static analysis
            try:
                check = self.loop.run_turn(self._prompt_static_analysis())
                return self._tests_passed(check.text)
            except Exception:
                return False

        for round_num in range(self.MAX_FIX_ROUNDS + 1):
            try:
                test_result = self.loop.run_turn(
                    f"Run the tests and report EXACT output:\n```\n{test_cmd}\n```\n"
                    f"Do not fix anything yet. Just run and report."
                )
                test_output  = test_result.text
                tests_passed = self._tests_passed(test_output)
            except Exception as e:
                test_output  = str(e)
                tests_passed = False

            if tests_passed:
                self.confirmation.notify(f"✅ Tests passing (round {round_num + 1})")
                return True

            if round_num >= self.MAX_FIX_ROUNDS:
                self.confirmation.notify(
                    f"⚠️  Tests still failing after {self.MAX_FIX_ROUNDS} rounds."
                )
                return False

            self.confirmation.notify(
                f"Tests failing (round {round_num + 1}). Analysing and fixing..."
            )
            try:
                self.loop.run_turn(self._prompt_intelligent_fix(test_output, round_num + 1))
            except Exception as e:
                return False

        return False

    # -----------------------------------------------------------------------
    # Phase 5: Self-review
    # -----------------------------------------------------------------------

    def _phase_self_review(self, task: str) -> list[str]:
        """Review the full diff, catch accidents. Return list of changed files."""
        try:
            review = self.loop.run_turn(self._prompt_self_review(task))

            # extract changed files from review text
            files = re.findall(r'[\w/.-]+\.\w+', review.text)
            files = list(dict.fromkeys(f for f in files if '/' in f or '.' in f))[:10]

            if not any(w in review.text.lower() for w in
                       ["approved", "lgtm", "looks good", "correct", "no issues"]):
                self.confirmation.notify("Self-review found issues — applying corrections...")
                self.loop.run_turn(
                    f"Self-review found issues:\n{review.text}\n\nFix them now. Be precise."
                )
        except Exception:
            files = []

        return files

    # -----------------------------------------------------------------------
    # Phase 6: Commit + PR (auto mode only)
    # -----------------------------------------------------------------------

    def _phase_commit_and_pr(
        self, task: str, tests_passed: bool, impl_summary: str
    ) -> str | None:
        """Commit, push, create PR. Returns PR URL or None."""
        from tools.git import (
            git_add, git_commit, git_push, git_remote_url,
            git_current_branch,
        )

        # smart commit message
        try:
            msg_result = self.loop.run_turn(
                "Write ONE commit message line for the changes just made.\n"
                "Format: 'fix: <what was wrong and how fixed>' or 'feat: <what was added>'\n"
                "Be specific. Reply with ONLY the commit message, nothing else."
            )
            commit_msg = msg_result.text.strip().splitlines()[0]
            if not commit_msg or len(commit_msg) < 5:
                commit_msg = f"fix: {task[:60]}"
        except Exception:
            commit_msg = f"fix: {task[:60]}"

        try:
            git_add(cwd=self.workspace)
            git_commit(commit_msg, cwd=self.workspace)
        except Exception as e:
            raise RuntimeError(f"Failed to commit: {e}")

        branch = git_current_branch(cwd=self.workspace)
        try:
            git_push(branch=branch, cwd=self.workspace)
        except Exception as e:
            raise RuntimeError(f"Failed to push: {e}")

        if not self.repo:
            remote = git_remote_url(cwd=self.workspace)
            if "github.com" in remote:
                self.repo = remote

        if not self.repo:
            return None

        from tools.github import create_pr
        from auto.pr_builder import PRBuilder
        from auto.clarifier import ClarificationContext
        from auto.planner import Plan

        ctx  = ClarificationContext(original_message=task)
        plan = Plan(title=task, summary="", steps=[], branch_name=branch)
        pr_content = PRBuilder().build(
            ctx                    = ctx,
            plan                   = plan,
            files_changed          = [],
            tests_passed           = tests_passed,
            implementation_summary = impl_summary[:500],
        )

        if not tests_passed:
            pr_content.body += "\n\n⚠️ Note: Tests did not fully pass. Review recommended."

        try:
            pr = create_pr(
                repo        = self.repo,
                title       = pr_content.title,
                body        = pr_content.body,
                head_branch = branch,
            )
            return pr.url
        except Exception:
            return None

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _detect_test_command(self) -> str | None:
        """Try to detect the test command from the workspace."""
        import os
        from pathlib import Path

        ws = Path(self.workspace)
        if (ws / "pytest.ini").exists() or (ws / "setup.py").exists():
            return "pytest"
        if (ws / "package.json").exists():
            return "npm test"
        if (ws / "Cargo.toml").exists():
            return "cargo test"
        if (ws / "go.mod").exists():
            return "go test ./..."
        if (ws / "Makefile").exists():
            return "make test"
        return None

    def _build_cli_summary(self, files: list[str], tests_passed: bool) -> str:
        lines = ["\n✅ Implementation complete."]
        if files:
            lines.append(f"\nFiles changed:")
            for f in files[:8]:
                lines.append(f"  • {f}")
        status = "✅ Tests passing" if tests_passed else "⚠️  Tests not run / check manually"
        lines.append(f"\n{status}")
        lines.append("\nReview with /diff before committing.")
        return "\n".join(lines)

    def _tests_passed(self, output: str) -> bool:
        lower = output.lower()
        if any(s in lower for s in ["0 failed", "no failures", "all tests passed",
                                     "tests passed", "✓", "lgtm", "approved"]):
            return True
        if any(s in lower for s in ["failed", "error:", "traceback",
                                     "exit code: 1", "syntax error"]):
            return False
        return any(s in lower for s in ["passed", "ok", "success"])

    # -----------------------------------------------------------------------
    # Prompts — ported from Rust system prompt patterns + our orchestrator
    # -----------------------------------------------------------------------

    def _prompt_understand(self, task: str) -> str:
        return f"""Before writing any code, build a complete understanding.

Task: {task}

Do ALL of the following:
1. Use glob_search and grep_search to find ALL files related to this task
2. Read each relevant file completely — don't skim
3. For an existing project: understand current implementation, data flow, patterns
4. For a new project: read any specs/README, understand requirements, identify structure needed
5. Run `git log --oneline -10` if this is an existing project to see recent changes
6. Find existing tests and read them

After reading, write a brief summary:
- What exists now (or what needs to be created)
- What the task requires
- Which files will be affected
- Any constraints or patterns to follow

Do NOT make any changes yet. Only read and understand."""

    def _prompt_root_cause(self, task: str) -> str:
        return f"""Identify the exact root cause or implementation target.

Task: {task}

For a bug fix:
1. State the EXACT root cause (file, function, line range)
2. Explain WHY this causes the problem
3. Confirm by finding the exact broken code

For a new feature:
1. State exactly what needs to be created
2. Where it fits in the existing architecture
3. What it depends on, what depends on it

Be specific. Do NOT start implementing yet."""

    def _prompt_generate_plan(self, task: str, root_summary: str) -> str:
        return f"""Generate a concrete implementation plan.

Task: {task}
Analysis: {root_summary[:400]}

Format your plan as:
PLAN:
1. [specific action] in [specific file or new file name]
2. [specific action] in [specific file]
...
TESTS: [test command to run, e.g. pytest tests/]
BRANCH: fix/[short-description] or feat/[short-description]

Be specific about file paths and what changes.
Keep it minimal — only what's needed."""

    def _prompt_implement(self, task: str, root_summary: str, plan: str) -> str:
        return f"""Implement the plan. Make all changes.

Task: {task}
Root cause / structure: {root_summary[:300]}
Plan: {plan[:500]}

Instructions:
- Read each file again before editing to confirm current state
- Make minimal targeted changes
- Don't refactor code unrelated to the task
- After each file edit, re-read to verify correctness
- Match the existing code style"""

    def _prompt_static_analysis(self) -> str:
        return """No test command detected. Do thorough static analysis.

For each changed file:
1. Re-read the entire file
2. Check for syntax errors, missing imports, undefined variables
3. Run `python -m py_compile <file>` for Python files
4. Check logic flow makes sense

If everything is correct, say "LGTM — no issues found."
Otherwise describe specific issues."""

    def _prompt_intelligent_fix(self, test_output: str, round_num: int) -> str:
        strategy = (
            "Try a completely different approach — the current one is not working."
            if round_num >= 3
            else "Fix the specific error shown."
        )
        return f"""Tests failing (round {round_num}/{self.MAX_FIX_ROUNDS}).

Test output:
```
{test_output[:1500]}
```

{strategy}

Steps:
1. Read the failing test to understand what it expects
2. Read the code path the test exercises
3. Find the SPECIFIC line that is wrong
4. Make the minimal fix
5. Do NOT change unrelated code"""

    def _prompt_self_review(self, task: str) -> str:
        return f"""Final self-review before finishing.

Task: {task}

Do ALL of the following:
1. Run `git diff HEAD` — read every changed line
2. Verify each change directly addresses the task
3. Check no unrelated files were accidentally modified
4. Confirm the task is actually solved
5. List all changed files

If everything is correct: "APPROVED — all changes look correct."
If issues found: describe them specifically."""
