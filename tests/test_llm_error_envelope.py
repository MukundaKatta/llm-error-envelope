"""Tests for llm_error_envelope."""

from __future__ import annotations

import os
import sys

# Make the suite runnable straight from a checkout with the stdlib runner
# (``python3 -m unittest discover -s tests``) as well as via an editable
# install + pytest. When the package is already importable this is a no-op.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from llm_error_envelope import (  # noqa: E402
    ErrorEnvelopeParser,
    ErrorType,
    LLMErrorEnvelope,
    Provider,
)

PARSER = ErrorEnvelopeParser()

ANTHROPIC_RATE_LIMIT = {
    "type": "error",
    "error": {
        "type": "rate_limit_error",
        "message": "Too many requests",
    },
}

ANTHROPIC_AUTH = {
    "type": "error",
    "error": {
        "type": "authentication_error",
        "message": "Invalid API key",
    },
}

ANTHROPIC_OVERLOADED = {
    "type": "error",
    "error": {
        "type": "overloaded_error",
        "message": "Service overloaded",
    },
}

OPENAI_RATE_LIMIT = {
    "error": {
        "message": "You exceeded your current quota",
        "type": "invalid_request_error",
        "code": "rate_limit_exceeded",
    }
}

OPENAI_CONTEXT = {
    "error": {
        "message": "This model's maximum context length is 4096 tokens",
        "type": "invalid_request_error",
        "code": "context_length_exceeded",
        "param": "messages",
    }
}

OPENAI_AUTH = {
    "error": {
        "message": "Incorrect API key",
        "type": "invalid_request_error",
        "code": "invalid_api_key",
    }
}

OPENAI_SERVER = {
    "error": {
        "message": "The server had an error",
        "type": "server_error",
        "code": "server_error",
    }
}


# ---------------------------------------------------------------------------
# ErrorType and Provider enums
# ---------------------------------------------------------------------------


def test_error_type_values():
    assert ErrorType.RATE_LIMIT.value == "rate_limit"
    assert ErrorType.AUTH.value == "auth"
    assert ErrorType.CONTEXT_LENGTH.value == "context_length"
    assert ErrorType.INVALID_REQUEST.value == "invalid_request"
    assert ErrorType.SERVER_ERROR.value == "server_error"
    assert ErrorType.NOT_FOUND.value == "not_found"
    assert ErrorType.TIMEOUT.value == "timeout"
    assert ErrorType.UNKNOWN.value == "unknown"


def test_provider_values():
    assert Provider.ANTHROPIC.value == "anthropic"
    assert Provider.OPENAI.value == "openai"
    assert Provider.UNKNOWN.value == "unknown"


# ---------------------------------------------------------------------------
# LLMErrorEnvelope
# ---------------------------------------------------------------------------


def test_envelope_is_retryable_rate_limit():
    env = LLMErrorEnvelope(
        provider=Provider.ANTHROPIC,
        error_type=ErrorType.RATE_LIMIT,
        message="Too many",
    )
    assert env.is_retryable is True


def test_envelope_is_retryable_server_error():
    env = LLMErrorEnvelope(
        provider=Provider.OPENAI,
        error_type=ErrorType.SERVER_ERROR,
        message="500",
    )
    assert env.is_retryable is True


def test_envelope_is_retryable_timeout():
    env = LLMErrorEnvelope(
        provider=Provider.UNKNOWN,
        error_type=ErrorType.TIMEOUT,
        message="timeout",
    )
    assert env.is_retryable is True


def test_envelope_not_retryable_auth():
    env = LLMErrorEnvelope(
        provider=Provider.ANTHROPIC,
        error_type=ErrorType.AUTH,
        message="Invalid key",
    )
    assert env.is_retryable is False


def test_envelope_not_retryable_invalid_request():
    env = LLMErrorEnvelope(
        provider=Provider.OPENAI,
        error_type=ErrorType.INVALID_REQUEST,
        message="bad param",
    )
    assert env.is_retryable is False


def test_envelope_not_retryable_context_length():
    env = LLMErrorEnvelope(
        provider=Provider.OPENAI,
        error_type=ErrorType.CONTEXT_LENGTH,
        message="too long",
    )
    assert env.is_retryable is False


def test_envelope_to_dict():
    env = LLMErrorEnvelope(
        provider=Provider.ANTHROPIC,
        error_type=ErrorType.RATE_LIMIT,
        message="Too many requests",
        status_code=429,
        request_id="req-abc",
    )
    d = env.to_dict()
    assert d["provider"] == "anthropic"
    assert d["error_type"] == "rate_limit"
    assert d["message"] == "Too many requests"
    assert d["status_code"] == 429
    assert d["request_id"] == "req-abc"
    assert d["is_retryable"] is True
    assert "raw" not in d


def test_envelope_to_dict_no_status():
    env = LLMErrorEnvelope(
        provider=Provider.UNKNOWN, error_type=ErrorType.UNKNOWN, message=""
    )
    d = env.to_dict()
    assert d["status_code"] is None


def test_envelope_repr_retryable():
    env = LLMErrorEnvelope(
        provider=Provider.ANTHROPIC,
        error_type=ErrorType.RATE_LIMIT,
        message="x",
        status_code=429,
    )
    r = repr(env)
    assert "anthropic" in r
    assert "rate_limit" in r
    assert "status=429" in r
    assert "retryable" in r


def test_envelope_repr_not_retryable():
    env = LLMErrorEnvelope(
        provider=Provider.OPENAI, error_type=ErrorType.AUTH, message="x"
    )
    r = repr(env)
    assert "retryable" not in r


# ---------------------------------------------------------------------------
# parse_anthropic
# ---------------------------------------------------------------------------


def test_parse_anthropic_rate_limit():
    env = PARSER.parse_anthropic(ANTHROPIC_RATE_LIMIT, status_code=429)
    assert env.provider == Provider.ANTHROPIC
    assert env.error_type == ErrorType.RATE_LIMIT
    assert env.message == "Too many requests"
    assert env.status_code == 429
    assert env.is_retryable is True


def test_parse_anthropic_auth():
    env = PARSER.parse_anthropic(ANTHROPIC_AUTH, status_code=401)
    assert env.error_type == ErrorType.AUTH
    assert env.is_retryable is False


def test_parse_anthropic_overloaded():
    env = PARSER.parse_anthropic(ANTHROPIC_OVERLOADED, status_code=529)
    assert env.error_type == ErrorType.SERVER_ERROR
    assert env.is_retryable is True


def test_parse_anthropic_permission_error():
    resp = {
        "type": "error",
        "error": {"type": "permission_error", "message": "No access"},
    }
    env = PARSER.parse_anthropic(resp)
    assert env.error_type == ErrorType.AUTH


def test_parse_anthropic_unknown_type_falls_back_to_status():
    resp = {
        "type": "error",
        "error": {"type": "some_new_error", "message": "msg"},
    }
    env = PARSER.parse_anthropic(resp, status_code=500)
    assert env.error_type == ErrorType.SERVER_ERROR


def test_parse_anthropic_request_id():
    env = PARSER.parse_anthropic(ANTHROPIC_RATE_LIMIT, request_id="req-xyz")
    assert env.request_id == "req-xyz"


def test_parse_anthropic_raw():
    env = PARSER.parse_anthropic(ANTHROPIC_RATE_LIMIT)
    assert env.raw is ANTHROPIC_RATE_LIMIT


def test_parse_anthropic_empty_error_block():
    resp = {"type": "error", "error": {}}
    env = PARSER.parse_anthropic(resp, status_code=429)
    assert env.error_type == ErrorType.RATE_LIMIT
    assert env.message == ""


def test_parse_anthropic_no_error_block():
    resp = {"type": "error"}
    env = PARSER.parse_anthropic(resp)
    assert env.provider == Provider.ANTHROPIC
    assert env.message == ""


# ---------------------------------------------------------------------------
# parse_openai
# ---------------------------------------------------------------------------


def test_parse_openai_rate_limit():
    env = PARSER.parse_openai(OPENAI_RATE_LIMIT, status_code=429)
    assert env.provider == Provider.OPENAI
    assert env.error_type == ErrorType.RATE_LIMIT
    assert env.is_retryable is True


def test_parse_openai_context_length():
    env = PARSER.parse_openai(OPENAI_CONTEXT, status_code=400)
    assert env.error_type == ErrorType.CONTEXT_LENGTH
    assert env.is_retryable is False


def test_parse_openai_auth():
    env = PARSER.parse_openai(OPENAI_AUTH, status_code=401)
    assert env.error_type == ErrorType.AUTH
    assert env.is_retryable is False


def test_parse_openai_server_error():
    env = PARSER.parse_openai(OPENAI_SERVER, status_code=500)
    assert env.error_type == ErrorType.SERVER_ERROR
    assert env.is_retryable is True


def test_parse_openai_message():
    env = PARSER.parse_openai(OPENAI_RATE_LIMIT)
    assert "quota" in env.message


def test_parse_openai_request_id():
    env = PARSER.parse_openai(OPENAI_RATE_LIMIT, request_id="r-123")
    assert env.request_id == "r-123"


def test_parse_openai_unknown_code_falls_back_to_status():
    resp = {"error": {"message": "oops", "type": "weird_error", "code": "totally_new"}}
    env = PARSER.parse_openai(resp, status_code=503)
    assert env.error_type == ErrorType.SERVER_ERROR


def test_parse_openai_no_error_block():
    resp = {}
    env = PARSER.parse_openai(resp, status_code=400)
    assert env.provider == Provider.OPENAI
    assert env.error_type == ErrorType.INVALID_REQUEST


# ---------------------------------------------------------------------------
# parse (auto-detect)
# ---------------------------------------------------------------------------


def test_parse_detects_anthropic_by_type_error():
    env = PARSER.parse(ANTHROPIC_RATE_LIMIT, status_code=429)
    assert env.provider == Provider.ANTHROPIC
    assert env.error_type == ErrorType.RATE_LIMIT


def test_parse_detects_anthropic_by_error_type():
    resp = {"error": {"type": "rate_limit_error", "message": "slow down"}}
    env = PARSER.parse(resp)
    assert env.provider == Provider.ANTHROPIC


def test_parse_detects_openai_by_code():
    env = PARSER.parse(OPENAI_RATE_LIMIT, status_code=429)
    assert env.provider == Provider.OPENAI
    assert env.error_type == ErrorType.RATE_LIMIT


def test_parse_detects_openai_by_param():
    env = PARSER.parse(OPENAI_CONTEXT, status_code=400)
    assert env.provider == Provider.OPENAI
    assert env.error_type == ErrorType.CONTEXT_LENGTH


def test_parse_unknown_provider():
    resp = {"some_field": "some_value"}
    env = PARSER.parse(resp)
    assert env.provider == Provider.UNKNOWN
    assert env.error_type == ErrorType.UNKNOWN


def test_parse_unknown_falls_back_to_status():
    resp = {"something": "bad"}
    env = PARSER.parse(resp, status_code=429)
    assert env.error_type == ErrorType.RATE_LIMIT


def test_parse_anthropic_is_complete_roundtrip():
    env = PARSER.parse(ANTHROPIC_AUTH, status_code=401)
    d = env.to_dict()
    assert d["provider"] == "anthropic"
    assert d["error_type"] == "auth"
    assert d["is_retryable"] is False
