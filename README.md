# llm-error-envelope

Normalize Anthropic and OpenAI error responses into a common envelope with categorized error types and retryability flags. Zero dependencies.

## Install

```bash
pip install llm-error-envelope
```

## Usage

```python
from llm_error_envelope import ErrorEnvelopeParser

parser = ErrorEnvelopeParser()

# Anthropic error dict
err = parser.parse_anthropic(
    {"type": "error", "error": {"type": "rate_limit_error", "message": "Too many requests"}},
    status_code=429,
)

print(err.error_type)    # ErrorType.RATE_LIMIT
print(err.is_retryable)  # True
print(err.message)       # "Too many requests"
print(err.provider)      # Provider.ANTHROPIC

# OpenAI error dict
err = parser.parse_openai(
    {"error": {"message": "context too long", "code": "context_length_exceeded"}},
    status_code=400,
)
print(err.error_type)    # ErrorType.CONTEXT_LENGTH
print(err.is_retryable)  # False

# Auto-detect
err = parser.parse(error_dict, status_code=429)

# JSON-serialisable summary (omits the raw payload)
err.to_dict()
# {'provider': 'anthropic', 'error_type': 'rate_limit', 'message': '...',
#  'status_code': 429, 'request_id': '', 'is_retryable': True}
```

### Driving a retry loop

`is_retryable` is the whole point of the envelope — it lets you decide whether
to back off and retry without re-implementing provider-specific rules:

```python
import time

from llm_error_envelope import ErrorEnvelopeParser

parser = ErrorEnvelopeParser()


def call_with_retry(send, *, max_attempts=3):
    """Call ``send()`` (which returns ``(status_code, json_dict)``) and retry
    only on errors the envelope marks as retryable."""
    for attempt in range(max_attempts):
        status, body = send()
        if status < 400:
            return body
        err = parser.parse(body, status_code=status)
        if not err.is_retryable or attempt == max_attempts - 1:
            raise RuntimeError(f"{err.provider.value} {err.error_type.value}: {err.message}")
        time.sleep(2 ** attempt)  # exponential backoff
```

## Error types

| ErrorType | Description | Retryable |
|-----------|-------------|-----------|
| `RATE_LIMIT` | Too many requests / quota exceeded | Yes |
| `SERVER_ERROR` | 5xx / overloaded | Yes |
| `TIMEOUT` | Request timed out | Yes |
| `AUTH` | Invalid key / permission denied | No |
| `CONTEXT_LENGTH` | Token limit exceeded | No |
| `INVALID_REQUEST` | Bad input / parameters | No |
| `NOT_FOUND` | Model or resource not found | No |
| `UNKNOWN` | Unrecognised error | No |

## LLMErrorEnvelope fields

| Field | Description |
|-------|-------------|
| `provider` | `Provider.ANTHROPIC`, `Provider.OPENAI`, or `Provider.UNKNOWN` |
| `error_type` | Normalised `ErrorType` |
| `message` | Human-readable error message |
| `status_code` | HTTP status code or `None` |
| `request_id` | Provider request ID |
| `is_retryable` | `True` for rate limit, server error, timeout (read-only property) |
| `raw` | Original error dict |

`LLMErrorEnvelope.to_dict()` returns a JSON-serialisable summary of all of the
above except `raw`.

## Parser API

| Method | Description |
|--------|-------------|
| `ErrorEnvelopeParser.parse_anthropic(response, *, status_code=None, request_id="")` | Parse a known Anthropic error dict. |
| `ErrorEnvelopeParser.parse_openai(response, *, status_code=None, request_id="")` | Parse a known OpenAI error dict. |
| `ErrorEnvelopeParser.parse(response, *, status_code=None, request_id="")` | Auto-detect the provider, then parse. |

All three methods are total: malformed or partial payloads never raise — they
fall back to HTTP-status classification and `Provider.UNKNOWN` / `ErrorType.UNKNOWN`.

This package ships a PEP 561 `py.typed` marker, so its inline type hints are
visible to `mypy`, `pyright`, and other type checkers in downstream projects.

## Auto-detection heuristic

1. Top-level `"type": "error"` → Anthropic
2. `error.type` in Anthropic error map → Anthropic
3. `error.code` or `error.param` present → OpenAI
4. `error.type` in OpenAI error map → OpenAI
5. Falls back to HTTP status code classification

## Development

The library has no runtime dependencies, and its tests run on a bare Python
interpreter with the standard-library test runner:

```bash
python3 -m unittest discover -s tests
```

For the full developer workflow (lint + pytest), install the dev extras:

```bash
pip install -e ".[dev]"
ruff check src tests
pytest tests/
```

## License

MIT
