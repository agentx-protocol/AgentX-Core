"""
agentx.utils
~~~~~~~~~~~~

Utility helpers: structured logging, LLM API calls, HTTP wrappers, retry logic.
"""

from __future__ import annotations

import os
import time
import json
import functools
from typing import Any, Optional

import structlog
import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer() if os.getenv("AGENTX_ENV") != "production"
        else structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(
        int(os.getenv("AGENTX_LOG_LEVEL", "20"))   # default INFO = 20
    ),
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)


def get_logger(name: str) -> structlog.BoundLogger:
    """Return a namespaced structlog logger."""
    return structlog.get_logger(name)


_logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# LLM API call
# ---------------------------------------------------------------------------

def call_llm_api(
    model: str,
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    api_key: Optional[str] = None,
) -> dict:
    """
    Call the appropriate LLM API based on the model prefix.

    Supports:
      - OpenAI models  (model starts with "gpt-" or "o1-")
      - Anthropic models (model starts with "claude-")

    Returns a normalised dict:
        {
            "content": str,          # text response (may be empty if tool_calls present)
            "tool_calls": list[dict], # list of tool call objects (may be empty)
            "error": str | None,
        }
    """
    if model.startswith("gpt-") or model.startswith("o1-") or model.startswith("o3-"):
        return _call_openai(model, messages, tools, temperature, max_tokens, api_key)
    elif model.startswith("claude-"):
        return _call_anthropic(model, messages, tools, temperature, max_tokens, api_key)
    else:
        _logger.warning("unknown_model_prefix", model=model, fallback="openai")
        return _call_openai(model, messages, tools, temperature, max_tokens, api_key)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type(requests.exceptions.RequestException),
    reraise=True,
)
def _call_openai(
    model: str,
    messages: list[dict],
    tools: Optional[list[dict]],
    temperature: float,
    max_tokens: int,
    api_key: Optional[str],
) -> dict:
    key = api_key or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        return {"content": "", "tool_calls": [], "error": "OPENAI_API_KEY not set."}

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]["message"]
        return {
            "content": choice.get("content") or "",
            "tool_calls": choice.get("tool_calls") or [],
            "error": None,
        }
    except requests.exceptions.HTTPError as exc:
        err = f"OpenAI API error {exc.response.status_code}: {exc.response.text[:200]}"
        _logger.error("openai_http_error", error=err)
        return {"content": "", "tool_calls": [], "error": err}
    except Exception as exc:
        _logger.error("openai_unexpected_error", error=str(exc))
        return {"content": "", "tool_calls": [], "error": str(exc)}


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type(requests.exceptions.RequestException),
    reraise=True,
)
def _call_anthropic(
    model: str,
    messages: list[dict],
    tools: Optional[list[dict]],
    temperature: float,
    max_tokens: int,
    api_key: Optional[str],
) -> dict:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        return {"content": "", "tool_calls": [], "error": "ANTHROPIC_API_KEY not set."}

    # Anthropic requires system message separate from messages
    system = ""
    filtered_messages = []
    for m in messages:
        if m["role"] == "system":
            system = m["content"]
        else:
            filtered_messages.append(m)

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": filtered_messages,
    }
    if system:
        payload["system"] = system
    if tools:
        # Convert OpenAI schema to Anthropic format
        payload["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in tools
        ]

    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            json=payload,
            headers=headers,
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()

        content_text = ""
        tool_calls = []
        for block in data.get("content", []):
            if block["type"] == "text":
                content_text += block["text"]
            elif block["type"] == "tool_use":
                # Normalise to OpenAI-style for internal use
                tool_calls.append({
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": block["name"],
                        "arguments": json.dumps(block.get("input", {})),
                    },
                })
        return {"content": content_text, "tool_calls": tool_calls, "error": None}
    except requests.exceptions.HTTPError as exc:
        err = f"Anthropic API error {exc.response.status_code}: {exc.response.text[:200]}"
        _logger.error("anthropic_http_error", error=err)
        return {"content": "", "tool_calls": [], "error": err}
    except Exception as exc:
        _logger.error("anthropic_unexpected_error", error=str(exc))
        return {"content": "", "tool_calls": [], "error": str(exc)}


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def http_get(url: str, params: Optional[dict] = None, timeout: int = 15) -> dict:
    """GET request with error handling. Returns {"data": ..., "error": ...}."""
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return {"data": resp.json(), "error": None}
    except requests.exceptions.HTTPError as exc:
        return {"data": None, "error": f"HTTP {exc.response.status_code}"}
    except requests.exceptions.ConnectionError:
        return {"data": None, "error": "Connection error"}
    except requests.exceptions.Timeout:
        return {"data": None, "error": "Request timed out"}
    except ValueError:
        return {"data": None, "error": "Invalid JSON response"}


def http_post(url: str, payload: dict, headers: Optional[dict] = None, timeout: int = 30) -> dict:
    """POST request with error handling. Returns {"data": ..., "error": ...}."""
    try:
        resp = requests.post(url, json=payload, headers=headers or {}, timeout=timeout)
        resp.raise_for_status()
        return {"data": resp.json(), "error": None}
    except requests.exceptions.HTTPError as exc:
        return {"data": None, "error": f"HTTP {exc.response.status_code}: {exc.response.text[:100]}"}
    except Exception as exc:
        return {"data": None, "error": str(exc)}


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def format_tool_results(results: list[dict]) -> str:
    """Format tool call results into a readable string for LLM context."""
    lines = []
    for r in results:
        tool_name = r.get("tool", "unknown")
        result = r.get("result", "")
        lines.append(f"[{tool_name}]: {result}")
    return "\n".join(lines)


def truncate(text: str, max_chars: int = 500) -> str:
    """Truncate long strings for logging."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"... [truncated {len(text) - max_chars} chars]"


def timed(func):
    """Decorator that logs execution time of a function."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        _logger.debug("function_timed", func=func.__name__, elapsed_ms=round(elapsed * 1000, 2))
        return result
    return wrapper


def load_env(path: str = ".env") -> None:
    """Load environment variables from a .env file (no-op if file missing)."""
    try:
        from dotenv import load_dotenv
        load_dotenv(path)
    except ImportError:
        pass
