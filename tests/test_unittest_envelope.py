"""Standard-library ``unittest`` suite for ``llm_error_envelope``.

This module mirrors and extends the pytest suite so the package can be
validated with **zero third-party dependencies**, matching the library's own
zero-dependency promise::

    python3 -m unittest discover -s tests

It exercises the real public API (``ErrorEnvelopeParser``, ``LLMErrorEnvelope``,
``ErrorType``, ``Provider``) rather than re-implementing any logic, and adds
coverage for several edge cases that the pytest suite does not assert on
(malformed error blocks, ``code: null`` OpenAI payloads, ambiguous
auto-detection, and the ``to_dict`` round trip).
"""

from __future__ import annotations

import json
import os
import sys
import unittest

# Allow running straight from a checkout (``python3 -m unittest discover``)
# without first installing the package, so the suite needs no build step and
# no third-party tooling.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from llm_error_envelope import (  # noqa: E402
    ErrorEnvelopeParser,
    ErrorType,
    LLMErrorEnvelope,
    Provider,
)

ANTHROPIC_RATE_LIMIT = {
    "type": "error",
    "error": {"type": "rate_limit_error", "message": "Too many requests"},
}
ANTHROPIC_AUTH = {
    "type": "error",
    "error": {"type": "authentication_error", "message": "Invalid API key"},
}
ANTHROPIC_OVERLOADED = {
    "type": "error",
    "error": {"type": "overloaded_error", "message": "Service overloaded"},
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


class EnumTests(unittest.TestCase):
    def test_error_type_values(self) -> None:
        self.assertEqual(ErrorType.RATE_LIMIT.value, "rate_limit")
        self.assertEqual(ErrorType.CONTEXT_LENGTH.value, "context_length")
        self.assertEqual(ErrorType.UNKNOWN.value, "unknown")

    def test_provider_values(self) -> None:
        self.assertEqual(Provider.ANTHROPIC.value, "anthropic")
        self.assertEqual(Provider.OPENAI.value, "openai")
        self.assertEqual(Provider.UNKNOWN.value, "unknown")

    def test_str_enum_membership(self) -> None:
        # Both enums subclass ``str`` so values compare equal to plain strings.
        self.assertEqual(ErrorType.AUTH, "auth")
        self.assertEqual(Provider.OPENAI, "openai")


class EnvelopeTests(unittest.TestCase):
    def test_retryable_types(self) -> None:
        for et in (ErrorType.RATE_LIMIT, ErrorType.SERVER_ERROR, ErrorType.TIMEOUT):
            env = LLMErrorEnvelope(Provider.UNKNOWN, et, "x")
            self.assertTrue(env.is_retryable, et)

    def test_non_retryable_types(self) -> None:
        for et in (
            ErrorType.AUTH,
            ErrorType.CONTEXT_LENGTH,
            ErrorType.INVALID_REQUEST,
            ErrorType.NOT_FOUND,
            ErrorType.UNKNOWN,
        ):
            env = LLMErrorEnvelope(Provider.UNKNOWN, et, "x")
            self.assertFalse(env.is_retryable, et)

    def test_default_fields(self) -> None:
        env = LLMErrorEnvelope(Provider.OPENAI, ErrorType.AUTH, "nope")
        self.assertIsNone(env.status_code)
        self.assertEqual(env.request_id, "")
        self.assertEqual(env.raw, {})

    def test_to_dict_excludes_raw_and_is_json_serialisable(self) -> None:
        env = LLMErrorEnvelope(
            provider=Provider.ANTHROPIC,
            error_type=ErrorType.RATE_LIMIT,
            message="Too many requests",
            status_code=429,
            request_id="req-abc",
            raw={"type": "error"},
        )
        d = env.to_dict()
        self.assertNotIn("raw", d)
        self.assertEqual(d["provider"], "anthropic")
        self.assertEqual(d["error_type"], "rate_limit")
        self.assertTrue(d["is_retryable"])
        # A real consumer serialises the envelope; make sure that works.
        self.assertEqual(json.loads(json.dumps(d))["status_code"], 429)

    def test_repr_reflects_retryability_and_status(self) -> None:
        retry = repr(
            LLMErrorEnvelope(
                Provider.ANTHROPIC, ErrorType.RATE_LIMIT, "x", status_code=429
            )
        )
        self.assertIn("anthropic", retry)
        self.assertIn("status=429", retry)
        self.assertIn("retryable", retry)

        no_retry = repr(LLMErrorEnvelope(Provider.OPENAI, ErrorType.AUTH, "x"))
        self.assertNotIn("retryable", no_retry)
        self.assertNotIn("status=", no_retry)


class ParseAnthropicTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = ErrorEnvelopeParser()

    def test_rate_limit(self) -> None:
        env = self.parser.parse_anthropic(ANTHROPIC_RATE_LIMIT, status_code=429)
        self.assertEqual(env.provider, Provider.ANTHROPIC)
        self.assertEqual(env.error_type, ErrorType.RATE_LIMIT)
        self.assertEqual(env.message, "Too many requests")
        self.assertTrue(env.is_retryable)

    def test_overloaded_maps_to_server_error(self) -> None:
        env = self.parser.parse_anthropic(ANTHROPIC_OVERLOADED, status_code=529)
        self.assertEqual(env.error_type, ErrorType.SERVER_ERROR)
        self.assertTrue(env.is_retryable)

    def test_unknown_type_falls_back_to_status(self) -> None:
        resp = {"type": "error", "error": {"type": "brand_new", "message": "m"}}
        env = self.parser.parse_anthropic(resp, status_code=500)
        self.assertEqual(env.error_type, ErrorType.SERVER_ERROR)

    def test_unknown_type_and_no_status_is_unknown(self) -> None:
        resp = {"type": "error", "error": {"type": "brand_new", "message": "m"}}
        env = self.parser.parse_anthropic(resp)
        self.assertEqual(env.error_type, ErrorType.UNKNOWN)

    def test_request_id_argument_wins(self) -> None:
        resp = {"type": "error", "error": {}, "request_id": "from-body"}
        env = self.parser.parse_anthropic(resp, request_id="from-arg")
        self.assertEqual(env.request_id, "from-arg")

    def test_request_id_falls_back_to_body(self) -> None:
        resp = {"type": "error", "error": {}, "request_id": "from-body"}
        env = self.parser.parse_anthropic(resp)
        self.assertEqual(env.request_id, "from-body")

    def test_raw_is_preserved(self) -> None:
        env = self.parser.parse_anthropic(ANTHROPIC_RATE_LIMIT)
        self.assertIs(env.raw, ANTHROPIC_RATE_LIMIT)

    def test_non_dict_error_block_is_tolerated(self) -> None:
        # Defensive: a malformed payload must not raise.
        resp = {"type": "error", "error": "oops"}
        env = self.parser.parse_anthropic(resp, status_code=500)
        self.assertEqual(env.provider, Provider.ANTHROPIC)
        self.assertEqual(env.message, "")
        self.assertEqual(env.error_type, ErrorType.SERVER_ERROR)

    def test_missing_error_block(self) -> None:
        env = self.parser.parse_anthropic({"type": "error"})
        self.assertEqual(env.provider, Provider.ANTHROPIC)
        self.assertEqual(env.message, "")


class ParseOpenAITests(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = ErrorEnvelopeParser()

    def test_rate_limit(self) -> None:
        env = self.parser.parse_openai(OPENAI_RATE_LIMIT, status_code=429)
        self.assertEqual(env.provider, Provider.OPENAI)
        self.assertEqual(env.error_type, ErrorType.RATE_LIMIT)
        self.assertTrue(env.is_retryable)

    def test_context_length_not_retryable(self) -> None:
        env = self.parser.parse_openai(OPENAI_CONTEXT, status_code=400)
        self.assertEqual(env.error_type, ErrorType.CONTEXT_LENGTH)
        self.assertFalse(env.is_retryable)

    def test_code_preferred_over_type(self) -> None:
        # ``type`` is the generic ``invalid_request_error`` but the specific
        # ``code`` should drive classification.
        env = self.parser.parse_openai(OPENAI_RATE_LIMIT)
        self.assertEqual(env.error_type, ErrorType.RATE_LIMIT)

    def test_type_used_when_no_code(self) -> None:
        resp = {"error": {"message": "boom", "type": "server_error"}}
        env = self.parser.parse_openai(resp)
        self.assertEqual(env.error_type, ErrorType.SERVER_ERROR)

    def test_null_code_falls_back_to_status(self) -> None:
        # Real OpenAI payloads frequently include ``"code": null``.
        resp = {"error": {"message": "boom", "type": "unmapped", "code": None}}
        env = self.parser.parse_openai(resp, status_code=503)
        self.assertEqual(env.error_type, ErrorType.SERVER_ERROR)

    def test_unknown_code_falls_back_to_status(self) -> None:
        resp = {"error": {"message": "x", "type": "weird", "code": "totally_new"}}
        env = self.parser.parse_openai(resp, status_code=503)
        self.assertEqual(env.error_type, ErrorType.SERVER_ERROR)

    def test_missing_error_block(self) -> None:
        env = self.parser.parse_openai({}, status_code=400)
        self.assertEqual(env.provider, Provider.OPENAI)
        self.assertEqual(env.error_type, ErrorType.INVALID_REQUEST)

    def test_non_dict_error_block_is_tolerated(self) -> None:
        env = self.parser.parse_openai({"error": 123}, status_code=401)
        self.assertEqual(env.provider, Provider.OPENAI)
        self.assertEqual(env.error_type, ErrorType.AUTH)


class ParseAutoDetectTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = ErrorEnvelopeParser()

    def test_detect_anthropic_by_top_level_type(self) -> None:
        env = self.parser.parse(ANTHROPIC_RATE_LIMIT, status_code=429)
        self.assertEqual(env.provider, Provider.ANTHROPIC)
        self.assertEqual(env.error_type, ErrorType.RATE_LIMIT)

    def test_detect_anthropic_by_error_type_map(self) -> None:
        resp = {"error": {"type": "rate_limit_error", "message": "slow down"}}
        env = self.parser.parse(resp)
        self.assertEqual(env.provider, Provider.ANTHROPIC)

    def test_detect_openai_by_code(self) -> None:
        env = self.parser.parse(OPENAI_RATE_LIMIT, status_code=429)
        self.assertEqual(env.provider, Provider.OPENAI)

    def test_detect_openai_by_param(self) -> None:
        env = self.parser.parse(OPENAI_CONTEXT, status_code=400)
        self.assertEqual(env.provider, Provider.OPENAI)
        self.assertEqual(env.error_type, ErrorType.CONTEXT_LENGTH)

    def test_code_takes_priority_over_anthropic_type(self) -> None:
        # ``invalid_request_error`` exists in both providers; the presence of a
        # ``code`` key must route to OpenAI per the documented heuristic.
        resp = {
            "error": {
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
                "message": "too long",
            }
        }
        env = self.parser.parse(resp, status_code=400)
        self.assertEqual(env.provider, Provider.OPENAI)
        self.assertEqual(env.error_type, ErrorType.CONTEXT_LENGTH)

    def test_unknown_provider_with_status_fallback(self) -> None:
        env = self.parser.parse({"something": "bad"}, status_code=429)
        self.assertEqual(env.provider, Provider.UNKNOWN)
        self.assertEqual(env.error_type, ErrorType.RATE_LIMIT)

    def test_unknown_provider_without_status(self) -> None:
        env = self.parser.parse({"some_field": "v"})
        self.assertEqual(env.provider, Provider.UNKNOWN)
        self.assertEqual(env.error_type, ErrorType.UNKNOWN)

    def test_roundtrip_to_dict(self) -> None:
        env = self.parser.parse(ANTHROPIC_AUTH, status_code=401)
        d = env.to_dict()
        self.assertEqual(d["provider"], "anthropic")
        self.assertEqual(d["error_type"], "auth")
        self.assertFalse(d["is_retryable"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
