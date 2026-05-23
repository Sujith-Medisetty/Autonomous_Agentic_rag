"""
Clarifier — generates questions to gather full context from the user.
Our addition: not in Rust project.

Used in auto mode to understand the problem before planning.
Knows when it has enough context to stop asking.
"""

from dataclasses import dataclass, field


@dataclass
class ClarificationContext:
    """Everything we know about a reported problem."""
    original_message:  str
    repo:              str | None       = None
    problem_area:      str | None       = None
    error_message:     str | None       = None
    reproduction:      str | None       = None
    environment:       str | None       = None
    when_started:      str | None       = None
    scope_constraint:  str | None       = None
    severity:          str | None       = None
    extra_context:     list[str]        = field(default_factory=list)
    # persisted here so it survives orchestrator recreation between Slack messages
    questions_asked:   set[str]         = field(default_factory=set)
    questions_count:   int              = 0

    def is_complete(self) -> bool:
        return bool(
            self.problem_area and
            (self.error_message or self.reproduction or len(self.extra_context) >= 1)
        )

    def to_summary(self) -> str:
        parts = [f"Problem: {self.original_message}"]
        if self.repo:
            parts.append(f"Repo: {self.repo}")
        if self.problem_area:
            parts.append(f"Area: {self.problem_area}")
        if self.error_message:
            parts.append(f"Error: {self.error_message}")
        if self.reproduction:
            parts.append(f"Reproduction: {self.reproduction}")
        if self.environment:
            parts.append(f"Environment: {self.environment}")
        if self.when_started:
            parts.append(f"When it started: {self.when_started}")
        if self.scope_constraint:
            parts.append(f"Constraint: {self.scope_constraint}")
        if self.extra_context:
            parts.append("Additional context:")
            parts.extend(f"  - {c}" for c in self.extra_context)
        return "\n".join(parts)


class Clarifier:
    """
    Generates targeted questions to gather context.
    State is stored in ClarificationContext so it persists
    across orchestrator instances (Slack message-by-message pattern).
    """

    MAX_QUESTIONS = 4

    QUESTION_TEMPLATES = [
        {
            "key":       "problem_area",
            "condition": lambda ctx: not ctx.problem_area,
            "question":  (
                "To find the right code, I need to narrow down the area. "
                "Which specific part of the application is affected? "
                "(e.g., login page, payment flow, API endpoint, background job)"
            ),
        },
        {
            "key":       "error_message",
            "condition": lambda ctx: not ctx.error_message and not ctx.reproduction,
            "question":  (
                "Is there a specific error message, stack trace, or log output? "
                "If yes, what does it say?"
            ),
        },
        {
            "key":       "environment",
            "condition": lambda ctx: not ctx.environment,
            "question":  (
                "Is this happening in production, staging, or can you reproduce it locally?"
            ),
        },
        {
            "key":       "when_started",
            "condition": lambda ctx: not ctx.when_started,
            "question":  (
                "When did this start? Was there a recent deploy, config change, or "
                "code change that might be related?"
            ),
        },
        {
            "key":       "scope_constraint",
            "condition": lambda ctx: not ctx.scope_constraint,
            "question":  (
                "Any constraints I should know about? "
                "For example: don't refactor X, keep backward compatibility, "
                "don't change the database schema, etc."
            ),
        },
    ]

    def next_question(self, ctx: ClarificationContext) -> str | None:
        """
        Return the next question to ask, or None if we have enough context.
        Uses ctx.questions_asked so state persists between orchestrator instances.
        """
        if ctx.is_complete() and ctx.questions_count >= 2:
            return None

        if ctx.questions_count >= self.MAX_QUESTIONS:
            return None

        for template in self.QUESTION_TEMPLATES:
            key = template["key"]
            if key not in ctx.questions_asked and template["condition"](ctx):
                ctx.questions_asked.add(key)
                ctx.questions_count += 1
                return template["question"]

        return None

    def parse_answer(
        self,
        ctx:      ClarificationContext,
        question_key: str,
        answer:   str,
    ) -> ClarificationContext:
        """Store a user's answer in the right context field."""
        answer = answer.strip()
        if not answer:
            return ctx

        # map key back to context field
        field_map = {
            "problem_area":    "problem_area",
            "error_message":   "error_message",
            "environment":     "environment",
            "when_started":    "when_started",
            "scope_constraint":"scope_constraint",
        }
        field = field_map.get(question_key)
        if field:
            setattr(ctx, field, answer)
        else:
            ctx.extra_context.append(answer)

        return ctx

    def extract_initial_context(
        self,
        message: str,
        ctx: ClarificationContext,
    ) -> ClarificationContext:
        """Extract context from the initial message before asking questions."""
        msg_lower = message.lower()

        if any(w in msg_lower for w in ["prod", "production", "live"]):
            ctx.environment = "production"
        elif any(w in msg_lower for w in ["staging", "stage", "uat"]):
            ctx.environment = "staging"
        elif any(w in msg_lower for w in ["local", "dev", "development"]):
            ctx.environment = "local"

        for word in ["since", "after", "since yesterday", "since last"]:
            if word in msg_lower:
                idx = msg_lower.index(word)
                ctx.when_started = message[idx:idx+50].strip()
                break

        import re
        error_match = re.search(r"error[:\s]+['\"]?([^'\"]+)['\"]?", message, re.IGNORECASE)
        if error_match:
            ctx.error_message = error_match.group(1).strip()

        return ctx
