"""
Thinking protocol for all models.
Our own addition — not in the Rust project.

Claude gets native extended thinking via API parameter.
Every other model gets thinking injected via system prompt (<thinking> tags).
Both produce the same output: thinking text + response text separated cleanly.
"""

THINKING_INJECTION = """
Before responding, think through the problem carefully.
Write your step-by-step reasoning inside <thinking> tags.
After </thinking>, write your final response.

Format:
<thinking>
[your reasoning, analysis, edge cases, plan]
</thinking>

[your actual response here]

Important:
- The <thinking> section is your scratchpad. Think freely.
- The response after </thinking> is what the user sees.
- Never skip the thinking step for coding tasks.
"""


class ThinkingProtocol:
    """
    Handles extended thinking for all providers uniformly.

    For Anthropic: use native thinking API parameter.
    For all others: inject thinking instructions into system prompt,
                    then parse <thinking> tags out of the response.
    """

    def __init__(self, enabled: bool = True, budget_tokens: int = 10000):
        self.enabled      = enabled
        self.budget_tokens = budget_tokens

    def prepare_request(
        self,
        provider: str,
        system_prompt: str,
        messages: list,
    ) -> tuple[str, list, dict | None]:
        """
        Returns (system_prompt, messages, thinking_config).
        thinking_config is only set for Anthropic native thinking.
        For others, thinking is injected into system_prompt.
        """
        if not self.enabled:
            return system_prompt, messages, None

        if provider == "anthropic":
            # native thinking — no prompt injection needed
            thinking_config = {
                "type": "enabled",
                "budget_tokens": self.budget_tokens,
            }
            return system_prompt, messages, thinking_config

        else:
            # inject thinking instructions into system prompt
            enhanced = THINKING_INJECTION + "\n\n" + system_prompt
            return enhanced, messages, None

    def parse_response(self, full_text: str, provider: str) -> tuple[str, str]:
        """
        Extract thinking and final response from model output.

        For Anthropic: thinking already separated by stream processor.
        For others: parse <thinking>...</thinking> tags.

        Returns (thinking_text, response_text).
        """
        if provider == "anthropic":
            # stream_processor already separates these for Claude
            return "", full_text

        if "<thinking>" not in full_text:
            return "", full_text

        start = full_text.find("<thinking>") + len("<thinking>")
        end   = full_text.find("</thinking>")

        if end == -1:
            # unclosed tag — treat everything after <thinking> as thinking
            return full_text[start:].strip(), ""

        thinking = full_text[start:end].strip()
        response = full_text[end + len("</thinking>"):].strip()

        return thinking, response
