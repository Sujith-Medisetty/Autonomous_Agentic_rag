"""
Slack message formatter — converts agent output to Slack Block Kit.
Handles plain text, plan display with buttons, PR notifications.
"""


def text_block(text: str) -> dict:
    return {"type": "section", "text": {"type": "mrkdwn", "text": text}}


def divider() -> dict:
    return {"type": "divider"}


def button(text: str, action_id: str, value: str, style: str = "default") -> dict:
    btn = {
        "type":      "button",
        "text":      {"type": "plain_text", "text": text},
        "action_id": action_id,
        "value":     value,
    }
    if style in ("primary", "danger"):
        btn["style"] = style
    return btn


def actions_block(buttons: list[dict]) -> dict:
    return {"type": "actions", "elements": buttons}


# ---------------------------------------------------------------------------
# Message builders
# ---------------------------------------------------------------------------

def format_thinking(message: str) -> list[dict]:
    """Status update while agent is working."""
    return [text_block(f"_{message}_")]


def format_question(question: str) -> list[dict]:
    """Clarifying question from agent."""
    return [
        divider(),
        text_block(f"❓ *Question:*\n{question}"),
    ]


def format_plan(plan_text: str) -> list[dict]:
    """Plan with Approve / Edit / Cancel buttons."""
    return [
        divider(),
        text_block(plan_text),
        divider(),
        actions_block([
            button("✅ Approve",      "plan_approve", "approve", style="primary"),
            button("✏️ Edit Plan",    "plan_edit",    "edit"),
            button("❌ Cancel",       "plan_cancel",  "cancel",  style="danger"),
        ]),
    ]


def format_implementing(branch: str) -> list[dict]:
    """Message shown while agent implements."""
    return [
        divider(),
        text_block(
            f"🔄 *Implementing...*\n"
            f"Branch: `{branch}`\n"
            f"_I'll post here when done._"
        ),
    ]


def format_pr_ready(pr_url: str, branch: str, files: list[str]) -> list[dict]:
    """PR raised notification."""
    files_str = "\n".join(f"• `{f}`" for f in files[:5]) if files else "_No files listed_"
    return [
        divider(),
        text_block(
            f"✅ *Done! PR raised:*\n"
            f"<{pr_url}|View Pull Request>\n\n"
            f"Branch: `{branch}`\n\n"
            f"*Files changed:*\n{files_str}"
        ),
    ]


def format_error(error: str) -> list[dict]:
    """Error notification."""
    return [
        divider(),
        text_block(
            f"❌ *Implementation failed*\n\n"
            f"```{error[:500]}```\n\n"
            f"You may need to finish this manually."
        ),
    ]


def format_cancelled() -> list[dict]:
    return [text_block("_Cancelled. Let me know if you need anything else._")]
