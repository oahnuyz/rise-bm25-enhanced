"""Bounded retries and usage extraction for Chat Completions."""
from __future__ import annotations

import random
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)
from openai import AuthenticationError as OpenAIAuthenticationError


# Errors that are deterministic failures — DO NOT retry.
NON_RETRIABLE_ERRORS = (
    BadRequestError,
    OpenAIAuthenticationError,
    PermissionDeniedError,
    NotFoundError,
)

# Errors that may be transient — retry with backoff.
RETRIABLE_ERRORS = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
)


class TerminatedResponseError(Exception):
    """Raised when DeepSeek returns a response that looks truncated/terminated."""


# Provider-aware helpers. Both DeepSeek and Xiaomi MiMo are OpenAI-compatible,
# but their token-usage payload differs:
#   - DeepSeek: usage.prompt_cache_hit_tokens (custom top-level field)
#   - MiMo / OpenAI standard: usage.prompt_tokens_details.cached_tokens
# `reasoning_tokens` is consistent across both: completion_tokens_details.reasoning_tokens.

def extract_cached_tokens(usage: Any) -> int:
    """Read the cached prompt-token count regardless of provider.

    DeepSeek puts it at `usage.prompt_cache_hit_tokens`. OpenAI/MiMo put it
    at `usage.prompt_tokens_details.cached_tokens`. Try both; return 0 if
    neither field is present or readable.
    """
    if usage is None:
        return 0
    n = int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
    if n:
        return n
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        try:
            return int(getattr(details, "cached_tokens", 0) or 0)
        except (TypeError, ValueError):
            return 0
    return 0


def extract_reasoning_tokens(usage: Any) -> int:
    """Read the reasoning-token count (completion_tokens_details.reasoning_tokens),
    consistent across DeepSeek / OpenAI / MiMo."""
    if usage is None:
        return 0
    d = getattr(usage, "completion_tokens_details", None)
    if d is None:
        return 0
    try:
        return int(getattr(d, "reasoning_tokens", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _looks_terminated(response: Any) -> bool:
    """Detect a DeepSeek 'terminated' response.

    Indicators (any of):
    - message.content is empty AND no tool_calls AND finish_reason == 'stop'
      (model returned nothing usable mid-stream)
    - finish_reason explicitly 'error' or contains 'terminated'
    """
    if not response.choices:
        return True
    choice = response.choices[0]
    finish = (choice.finish_reason or "").lower()
    if finish in ("error", "terminated") or "terminated" in finish:
        return True
    msg = choice.message
    content = (msg.content or "").strip()
    has_tool_calls = bool(getattr(msg, "tool_calls", None))
    if not content and not has_tool_calls and finish == "stop":
        return True
    return False


def chat_with_retry(
    client: OpenAI,
    *,
    max_retries: int = 5,
    initial_backoff: float = 1.5,
    backoff_factor: float = 2.0,
    backoff_cap: float = 30.0,
    jitter: float = 0.25,
    on_backoff=None,
    **kwargs: Any,
) -> Any:
    """Call client.chat.completions.create with retry on transient errors.

    Backoff schedule (with jitter): 1.5s, 3s, 6s, 12s, 24s (capped at 30).

    Returns the response object on first success; raises the last exception (or
    a TerminatedResponseError) after `max_retries` failed attempts.
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(**kwargs)
            if _looks_terminated(response):
                last_exc = TerminatedResponseError(
                    f"response looked terminated/empty on attempt {attempt + 1}; "
                    f"finish_reason={response.choices[0].finish_reason!r}"
                )
            else:
                return response
        except NON_RETRIABLE_ERRORS as e:
            # Deterministic failure — propagate immediately
            raise
        except RETRIABLE_ERRORS as e:
            last_exc = e
        except APIError as e:
            # Other API errors — treat as retriable but be cautious
            last_exc = e
        except Exception as e:
            # Unknown error — log and retry once or twice
            last_exc = e

        # backoff with multiplicative + jitter
        if attempt < max_retries - 1:
            backoff = min(backoff_cap, initial_backoff * (backoff_factor ** attempt))
            backoff *= 1.0 + random.uniform(-jitter, jitter)
            wait = max(0.5, backoff)
            if on_backoff is not None:
                on_backoff(wait)
            time.sleep(wait)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"chat_with_retry: {max_retries} attempts failed (no exception captured)")
