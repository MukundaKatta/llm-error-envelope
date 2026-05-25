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
| `is_retryable` | `True` for rate limit, server error, timeout |
| `raw` | Original error dict |

## Auto-detection heuristic

1. Top-level `"type": "error"` → Anthropic
2. `error.type` in Anthropic error map → Anthropic
3. `error.code` or `error.param` present → OpenAI
4. `error.type` in OpenAI error map → OpenAI
5. Falls back to HTTP status code classification

## License

MIT
