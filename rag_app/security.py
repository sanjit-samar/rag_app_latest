"""Step 7: Security / basic prompt-injection protection.

WHY?
Catch obvious injection attempts such as "ignore previous
instructions". This is a plain keyword filter, not a real defense --
it's trivially bypassed by paraphrasing or encoding tricks. For a
real deployment, pair this with an actual moderation/guardrail model
rather than relying on substring matching alone.
"""

from . import config


def is_safe_query(query: str, blocked_patterns=config.BLOCKED_PATTERNS) -> bool:
    query_lower = query.lower()
    return not any(pattern in query_lower for pattern in blocked_patterns)
