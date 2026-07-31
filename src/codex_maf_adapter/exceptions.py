"""Public, caller-actionable error categories for the Codex adapter."""

from agent_framework.exceptions import (
    ChatClientException,
    ChatClientInvalidRequestException,
    ChatClientInvalidResponseException,
)


class CodexModelUnavailableError(ChatClientException):
    """The requested model or endpoint is unavailable."""


class CodexRateLimitError(ChatClientException):
    """The subscription or service rate limit was reached."""


class CodexInvalidOptionError(ChatClientInvalidRequestException):
    """A request option was rejected by the Codex backend."""


class CodexBackendProtocolError(ChatClientInvalidResponseException):
    """The backend response no longer matches the supported contract."""


class CodexTransientError(ChatClientException):
    """A temporary backend or network failure that may be retried."""
