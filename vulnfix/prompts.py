"""The instruction format for vulnerability -> fix.

We use a chat format (system / user / assistant) so we can rely on the model's
own chat template. Training masks everything up to the assistant turn, so loss
is computed only on the fix the model should learn to produce.
"""
from __future__ import annotations

from typing import Optional

SYSTEM_PROMPT = (
    "You are a secure-coding assistant that fixes security vulnerabilities in Java code. "
    "Given a vulnerable Java snippet (and, when provided, its CWE and a short description), "
    "return a corrected version that removes the vulnerability using secure, idiomatic, "
    "standards-compliant Java while preserving the original functionality. "
    "Respond with the fixed Java code in a ```java code block, followed by a brief "
    "explanation of what was changed and why."
)


def build_user_message(
    vulnerable_code: str,
    cwe: Optional[str] = None,
    description: Optional[str] = None,
) -> str:
    parts = []
    if cwe and description:
        parts.append(f"Vulnerability: {cwe} — {description}")
    elif cwe:
        parts.append(f"Vulnerability: {cwe}")
    elif description:
        parts.append(f"Vulnerability: {description}")
    parts.append("Vulnerable Java code:\n```java\n" + vulnerable_code.strip() + "\n```")
    parts.append("Provide the secure fixed version.")
    return "\n\n".join(parts)


def build_assistant_message(fixed_code: str, explanation: Optional[str] = None) -> str:
    answer = "```java\n" + fixed_code.strip() + "\n```"
    if explanation:
        answer += "\n\n" + explanation.strip()
    return answer


def build_messages(
    vulnerable_code: str,
    cwe: Optional[str] = None,
    description: Optional[str] = None,
    fixed_code: Optional[str] = None,
    explanation: Optional[str] = None,
) -> list[dict]:
    """Build the chat messages. If fixed_code is None, the assistant turn is
    omitted (inference/prompt mode); otherwise it's included (training)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(vulnerable_code, cwe, description)},
    ]
    if fixed_code is not None:
        messages.append(
            {"role": "assistant", "content": build_assistant_message(fixed_code, explanation)}
        )
    return messages
