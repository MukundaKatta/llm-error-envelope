"""Normalize Anthropic and OpenAI error responses into a common envelope.

Example::

    from llm_error_envelope import ErrorEnvelopeParser

    parser = ErrorEnvelopeParser()

    # From an Anthropic error dict
    err = parser.parse_anthropic({"type": "error", "error": {
        "type": "rate_limit_error",
        "message": "Too many requests",
    }}, status_code=429)

    print(err.error_type)    # ErrorType.RATE_LIMIT
    print(err.is_retryable)  # True
    print(err.message)       # "Too many requests"

    # Auto-detect provider
    err = parser.parse(response_dict)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Provider(str, Enum):
    """Detected LLM provider."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    UNKNOWN = "unknown"


class ErrorType(str, Enum):
    """Normalised error category."""

    RATE_LIMIT = "rate_limit"
    AUTH = "auth"
    CONTEXT_LENGTH = "context_length"
    INVALID_REQUEST = "invalid_request"
    SERVER_ERROR = "server_error"
    NOT_FOUND = "not_found"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"


# Retryable error types
_RETRYABLE: frozenset[ErrorType] = frozenset(
    [ErrorType.RATE_LIMIT, ErrorType.SERVER_ERROR, ErrorType.TIMEOUT]
)

# Anthropic error type strings → ErrorType
_ANTHROPIC_TYPE_MAP: dict[str, ErrorType] = {
    "rate_limit_error": ErrorType.RATE_LIMIT,
    "authentication_error": ErrorType.AUTH,
    "permission_error": ErrorType.AUTH,
    "invalid_request_error": ErrorType.INVALID_REQUEST,
    "not_found_error": ErrorType.NOT_FOUND,
    "overloaded_error": ErrorType.SERVER_ERROR,
    "api_error": ErrorType.SERVER_ERROR,
}

# OpenAI error code strings → ErrorType
_OPENAI_CODE_MAP: dict[str, ErrorType] = {
    "rate_limit_exceeded": ErrorType.RATE_LIMIT,
    "insufficient_quota": ErrorType.RATE_LIMIT,
    "invalid_api_key": ErrorType.AUTH,
    "no_such_model": ErrorType.NOT_FOUND,
    "model_not_found": ErrorType.NOT_FOUND,
    "context_length_exceeded": ErrorType.CONTEXT_LENGTH,
    "max_tokens_exceeded": ErrorType.CONTEXT_LENGTH,
    "invalid_request_error": ErrorType.INVALID_REQUEST,
    "server_error": ErrorType.SERVER_ERROR,
    "timeout": ErrorType.TIMEOUT,
}

# HTTP status code → ErrorType fallback
_STATUS_MAP: dict[int, ErrorType] = {
    400: ErrorType.INVALID_REQUEST,
    401: ErrorType.AUTH,
    403: ErrorType.AUTH,
    404: ErrorType.NOT_FOUND,
    408: ErrorType.TIMEOUT,
    429: ErrorType.RATE_LIMIT,
    500: ErrorType.SERVER_ERROR,
    502: ErrorType.SERVER_ERROR,
    503: ErrorType.SERVER_ERROR,
    504: ErrorType.TIMEOUT,
}


@dataclass
class LLMErrorEnvelope:
    """Normalised LLM API error.

    Attributes:
        provider:    Detected provider.
        error_type:  Normalised error category.
        message:     Human-readable error message.
        status_code: HTTP status code, or ``None``.
        request_id:  Provider request/trace ID, or empty string.
        raw:         Original error dict.
    """

    provider: Provider
    error_type: ErrorType
    message: str
    status_code: int | None = None
    request_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_retryable(self) -> bool:
        """``True`` if this error type is safe to retry."""
        return self.error_type in _RETRYABLE

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation (excludes ``raw``)."""
        return {
            "provider": self.provider.value,
            "error_type": self.error_type.value,
            "message": self.message,
            "status_code": self.status_code,
            "request_id": self.request_id,
            "is_retryable": self.is_retryable,
        }

    def __repr__(self) -> str:
        retry = ", retryable" if self.is_retryable else ""
        code = f", status={self.status_code}" if self.status_code else ""
        return (
            f"LLMErrorEnvelope(provider={self.provider.value!r}, "
            f"type={self.error_type.value!r}"
            f"{code}{retry})"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _error_type_from_status(status_code: int | None) -> ErrorType:
    if status_code is None:
        return ErrorType.UNKNOWN
    return _STATUS_MAP.get(status_code, ErrorType.UNKNOWN)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class ErrorEnvelopeParser:
    """Parse LLM API error dicts into :class:`LLMErrorEnvelope` objects.

    Example::

        parser = ErrorEnvelopeParser()
        err = parser.parse_anthropic(error_dict, status_code=429)
        err = parser.parse_openai(error_dict, status_code=400)
        err = parser.parse(error_dict)   # auto-detect
    """

    def parse_anthropic(
        self,
        response: dict[str, Any],
        *,
        status_code: int | None = None,
        request_id: str = "",
    ) -> LLMErrorEnvelope:
        """Parse an Anthropic error response dict.

        Anthropic errors have shape::

            {
                "type": "error",
                "error": {
                    "type": "rate_limit_error",
                    "message": "...",
                }
            }

        Args:
            response:    Raw Anthropic error response dict.
            status_code: HTTP status code if available.
            request_id:  Request ID header value if available.

        Returns:
            Populated :class:`LLMErrorEnvelope`.
        """
        error_block = response.get("error") or {}
        if not isinstance(error_block, dict):
            error_block = {}

        raw_type = error_block.get("type", "") or ""
        message = error_block.get("message", "") or ""

        error_type = _ANTHROPIC_TYPE_MAP.get(raw_type)
        if error_type is None:
            error_type = _error_type_from_status(status_code)

        rid = request_id or response.get("request_id", "") or ""

        return LLMErrorEnvelope(
            provider=Provider.ANTHROPIC,
            error_type=error_type,
            message=message,
            status_code=status_code,
            request_id=rid,
            raw=response,
        )

    def parse_openai(
        self,
        response: dict[str, Any],
        *,
        status_code: int | None = None,
        request_id: str = "",
    ) -> LLMErrorEnvelope:
        """Parse an OpenAI error response dict.

        OpenAI errors have shape::

            {
                "error": {
                    "message": "...",
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            }

        Args:
            response:    Raw OpenAI error response dict.
            status_code: HTTP status code if available.
            request_id:  Request ID header value if available.

        Returns:
            Populated :class:`LLMErrorEnvelope`.
        """
        error_block = response.get("error") or {}
        if not isinstance(error_block, dict):
            error_block = {}

        message = error_block.get("message", "") or ""
        raw_code = error_block.get("code", "") or ""
        raw_type = error_block.get("type", "") or ""

        # Prefer code over type for mapping
        error_type = _OPENAI_CODE_MAP.get(raw_code) or _OPENAI_CODE_MAP.get(raw_type)
        if error_type is None:
            error_type = _error_type_from_status(status_code)

        rid = request_id or ""

        return LLMErrorEnvelope(
            provider=Provider.OPENAI,
            error_type=error_type,
            message=message,
            status_code=status_code,
            request_id=rid,
            raw=response,
        )

    def parse(
        self,
        response: dict[str, Any],
        *,
        status_code: int | None = None,
        request_id: str = "",
    ) -> LLMErrorEnvelope:
        """Auto-detect provider and parse the error response.

        Detection heuristic:
        - Has ``"error.type"`` matching Anthropic patterns → Anthropic
        - Has ``"type": "error"`` at top level → Anthropic
        - Has ``"error.code"`` or ``"error.param"`` → OpenAI
        - Falls back to :class:`Provider.UNKNOWN`.

        Args:
            response:    Raw error response dict.
            status_code: HTTP status code if available.
            request_id:  Request ID if available.

        Returns:
            Populated :class:`LLMErrorEnvelope`.
        """
        error_block = response.get("error") or {}
        if not isinstance(error_block, dict):
            error_block = {}

        raw_type = error_block.get("type", "") or ""

        # OpenAI: has "code" or "param" in error block — check BEFORE Anthropic
        # type map because "invalid_request_error" appears in both providers
        if "code" in error_block or "param" in error_block:
            return self.parse_openai(
                response, status_code=status_code, request_id=request_id
            )

        # Anthropic: top-level "type": "error"
        if response.get("type") == "error":
            return self.parse_anthropic(
                response, status_code=status_code, request_id=request_id
            )

        # Anthropic: error.type is in the Anthropic-specific map
        if raw_type in _ANTHROPIC_TYPE_MAP:
            return self.parse_anthropic(
                response, status_code=status_code, request_id=request_id
            )

        # OpenAI: error.type in OpenAI map
        if raw_type in _OPENAI_CODE_MAP:
            return self.parse_openai(
                response, status_code=status_code, request_id=request_id
            )

        # Unknown — best-effort from status code
        message = error_block.get("message", "") or ""
        error_type = _error_type_from_status(status_code)
        return LLMErrorEnvelope(
            provider=Provider.UNKNOWN,
            error_type=error_type,
            message=message,
            status_code=status_code,
            request_id=request_id,
            raw=response,
        )
