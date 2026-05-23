"""
Plan dataclasses — used by IntelligentRunner and PRBuilder.

The Planner class was removed — plan generation now happens
inside IntelligentRunner via the agentic loop (core/runner.py).
These dataclasses remain as shared data structures.
"""

from dataclasses import dataclass, field


@dataclass
class PlanStep:
    number:      int
    description: str
    file_path:   str | None = None
    action:      str        = "modify"   # modify / create / delete / test / run


@dataclass
class Plan:
    title:           str
    summary:         str
    steps:           list[PlanStep]
    branch_name:     str
    files_to_change: list[str]  = field(default_factory=list)
    tests_to_run:    str | None = None

    def format_for_display(self) -> str:
        """Format plan for display."""
        lines = [f"*{self.title}*\n"]
        for step in self.steps:
            file_hint = f" — `{step.file_path}`" if step.file_path else ""
            lines.append(f"{step.number}. {step.description}{file_hint}")
        if self.files_to_change:
            lines.append(
                f"\n*Files:* {', '.join(f'`{f}`' for f in self.files_to_change[:5])}"
            )
        if self.tests_to_run:
            lines.append(f"*Tests:* `{self.tests_to_run}`")
        lines.append(f"\n*Branch:* `{self.branch_name}`")
        return "\n".join(lines)
