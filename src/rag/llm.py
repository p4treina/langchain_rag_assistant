"""OpenAI-compatible LLM client with rate limiting, retries and a disk cache."""

import hashlib
import json
import logging
import random
import re
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import openai
from pydantic import BaseModel, ValidationError

from rag import config

logger = logging.getLogger(__name__)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

# Monotonic time of the last real (uncached) call per role, for the rate limiter.
_last_call: dict[str, float] = {}


@dataclass
class LLMResponse:
    """One chat completion, live or from the cache."""

    text: str
    model: str  # model version reported by the provider (aliases like *-latest drift)
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_s: float
    cached: bool = False


@cache
def _client(role: str) -> openai.OpenAI:
    s = config.llm_settings(role)
    # Retries are handled here (with logging and Retry-After), not inside the SDK.
    return openai.OpenAI(
        base_url=s.base_url, api_key=s.api_key, timeout=config.LLM_TIMEOUT_S, max_retries=0
    )


def cache_key(model: str, messages: list[dict], temperature: float) -> str:
    """Stable hash of everything that determines the response."""
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _cache_path(key: str, cache_dir: Path) -> Path:
    return cache_dir / key[:2] / f"{key}.json"


def _wait_for_slot(role: str, min_interval_s: float) -> None:
    last = _last_call.get(role)
    if last is not None:
        wait = min_interval_s - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
    _last_call[role] = time.monotonic()


def _is_retryable(err: Exception) -> bool:
    if isinstance(err, openai.APIConnectionError):  # includes timeouts
        return True
    return isinstance(err, openai.APIStatusError) and (
        err.status_code == 429 or err.status_code >= 500
    )


def backoff_delay(attempt: int, retry_after: float | None = None) -> float:
    """Seconds to wait before retry number `attempt` (1-based): exponential with jitter.

    A provider Retry-After hint wins when it asks for a longer wait.
    """
    delay = min(config.LLM_BACKOFF_MAX_S, config.LLM_BACKOFF_BASE_S * 2 ** (attempt - 1))
    delay += random.uniform(0, delay / 4)
    return max(delay, retry_after or 0.0)


def _retry_after(err: Exception) -> float | None:
    response = getattr(err, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value else None
    except ValueError:
        return None


def chat(
    role: str,
    messages: list[dict],
    temperature: float = 0.0,
    cache_dir: Path = config.LLM_CACHE_DIR,
) -> LLMResponse:
    """Run a chat completion for a role, served from the disk cache when possible.

    Args:
        role: "gen" or "judge"; selects base URL, key, model and rate limit.
        messages: OpenAI-style chat messages.
        temperature: Sampling temperature (0 for reproducibility).
        cache_dir: Response cache directory, keyed by (model, messages, temperature).

    Returns:
        The response text with token usage and latency.

    Raises:
        openai.OpenAIError: When a non-retryable error occurs or retries are exhausted.
    """
    s = config.llm_settings(role)
    key = cache_key(s.model, messages, temperature)
    path = _cache_path(key, cache_dir)
    if path.exists():
        entry = json.loads(path.read_text())
        resp = LLMResponse(**entry["response"])
        resp.cached = True
        logger.info("%s cache hit (%s)", role, key[:12])
        return resp

    for attempt in range(1, config.LLM_MAX_ATTEMPTS + 1):
        _wait_for_slot(role, s.min_interval_s)
        start = time.perf_counter()
        try:
            completion = _client(role).chat.completions.create(
                model=s.model, messages=messages, temperature=temperature
            )
            break
        except Exception as err:
            if not _is_retryable(err) or attempt == config.LLM_MAX_ATTEMPTS:
                raise
            delay = backoff_delay(attempt, _retry_after(err))
            logger.warning(
                "%s call failed (%s: %s); retry %d/%d in %.1fs",
                role,
                type(err).__name__,
                str(err)[:200],
                attempt,
                config.LLM_MAX_ATTEMPTS - 1,
                delay,
            )
            time.sleep(delay)

    usage = completion.usage
    resp = LLMResponse(
        text=completion.choices[0].message.content or "",
        model=completion.model or s.model,
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        latency_s=round(time.perf_counter() - start, 3),
    )
    logger.info(
        "%s %s: %.2fs, %s prompt + %s completion tokens",
        role,
        resp.model,
        resp.latency_s,
        resp.prompt_tokens,
        resp.completion_tokens,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "request": {"model": s.model, "messages": messages, "temperature": temperature},
        "response": asdict(resp),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(entry, ensure_ascii=False, indent=1))
    return resp


def parse_json[T: BaseModel](text: str, model: type[T]) -> T:
    """Parse a model reply into `model` tolerantly: strip code fences and surrounding prose.

    Raises:
        ValueError: If no valid JSON object matching `model` can be extracted.
    """
    cleaned = _FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the reply")
    try:
        # strict=False accepts raw newlines/tabs inside strings, which models often emit
        return model.model_validate(json.loads(cleaned[start : end + 1], strict=False))
    except (json.JSONDecodeError, ValidationError) as err:
        raise ValueError(f"invalid JSON: {err}") from err
