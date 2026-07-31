from __future__ import annotations

import asyncio
import logging
from collections.abc import (
    Awaitable,
    Mapping,
    MutableMapping,
    Sequence,
)
from typing import Any, ClassVar, NoReturn, cast

import httpx
from agent_framework.openai import OpenAIChatClient
from agent_framework import (
    ChatResponse,
    ChatResponseUpdate,
    Message,
    ResponseStream,
)
from agent_framework.exceptions import (
    ChatClientContentFilterException,
    ChatClientInvalidAuthException,
    ContentError,
)
from openai import (
    APIConnectionError,
    APIStatusError,
    AsyncOpenAI,
    BadRequestError,
)

from .codex_oauth import CodexOAuthCredential
from .exceptions import (
    CodexBackendProtocolError,
    CodexInvalidOptionError,
    CodexModelUnavailableError,
    CodexRateLimitError,
    CodexTransientError,
)


DEFAULT_CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
logger = logging.getLogger(__name__)

_SERIALIZED_RUNTIME_KEYS = {
    "chat_middleware",
    "function_middleware",
    "instruction_role",
    "otel_provider_name",
    "provider",
    "service_url",
}
_SERIALIZED_AUTH_KEYS = {"client", "credential", "http_transport"}


class CodexResponseStream(ResponseStream[ChatResponseUpdate, ChatResponse]):
    """A response stream that can be drained and closed explicitly."""

    def __init__(
        self,
        inner: ResponseStream[ChatResponseUpdate, ChatResponse],
    ) -> None:
        self._codex_close_lock = asyncio.Lock()
        self._codex_closed = False

        async def finalize(_: Sequence[ChatResponseUpdate]) -> ChatResponse:
            return await inner.get_final_response()

        super().__init__(inner, finalizer=finalize)

    async def aclose(self) -> None:
        """Drain the response and release its HTTP connection."""
        async with self._codex_close_lock:
            if self._codex_closed:
                return
            try:
                async for _ in self:
                    pass
            finally:
                self._codex_closed = True


def _http_failure_category(status_code: int) -> str:
    if status_code in (401, 403):
        return "authentication"
    if status_code == 429:
        return "rate_limit"
    if status_code >= 500:
        return "service"
    return "request"


def _safe_request_id(value: Any) -> str | None:
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        return None
    if not all(character.isalnum() or character in "._-" for character in value):
        return None
    return value


async def _log_failed_response(response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    logger.warning(
        "Codex subscription request returned HTTP %d.",
        response.status_code,
        extra={
            "event": "codex.request.failed",
            "provider": "codex_subscription",
            "http_status": response.status_code,
            "failure_category": _http_failure_category(response.status_code),
        },
    )


class _CodexOAuthRetryAuth(httpx.Auth):
    """Apply Codex OAuth headers and retry one rejected buffered request."""

    requires_request_body = True

    def __init__(
        self,
        credential: CodexOAuthCredential,
    ) -> None:
        self._credential = credential

    async def _apply_headers(self, request: httpx.Request) -> str:
        access_token = await self._credential.get_access_token()
        account_id = await self._credential.get_account_id()
        request.headers["Authorization"] = f"Bearer {access_token}"
        request.headers["ChatGPT-Account-Id"] = account_id
        request.headers["originator"] = "microsoft-agent-framework"
        return access_token

    async def async_auth_flow(self, request: httpx.Request):
        rejected_token = await self._apply_headers(request)
        response = yield request

        if response.status_code not in (401, 403):
            return

        logger.warning(
            "Codex subscription authentication returned HTTP %d; "
            "refreshing OAuth state and retrying once.",
            response.status_code,
            extra={
                "event": "codex.auth.retry",
                "provider": "codex_subscription",
                "http_status": response.status_code,
                "failure_category": "authentication",
                "retry_attempt": 1,
            },
        )
        await response.aclose()
        try:
            refreshed = await self._credential.refresh_after_rejection(rejected_token)
        except Exception:
            logger.error(
                "Codex OAuth refresh after authentication rejection failed.",
                extra={
                    "event": "codex.auth.refresh_failed",
                    "provider": "codex_subscription",
                    "failure_category": "authentication",
                },
            )
            raise
        logger.info(
            "Codex OAuth state is ready for one authentication retry.",
            extra={
                "event": "codex.auth.refresh_ready",
                "provider": "codex_subscription",
                "refresh_performed": refreshed,
                "retry_attempt": 1,
            },
        )
        await self._apply_headers(request)
        yield request


class CodexSubscriptionChatClient(OpenAIChatClient):
    """Stateless MAF client authenticated by a ChatGPT Codex subscription."""

    STORES_BY_DEFAULT: ClassVar[bool] = False
    OTEL_PROVIDER_NAME: ClassVar[str] = "openai.codex_subscription"
    INJECTABLE: ClassVar[set[str]] = {"credential"}

    _SENSITIVE_HEADER_NAMES: ClassVar[frozenset[str]] = frozenset({
        "authorization",
        "cookie",
        "proxy-authorization",
        "x-api-key",
    })
    _STATELESS_VALUE_OPTIONS: ClassVar[tuple[str, ...]] = (
        "conversation_id",
        "previous_response_id",
        "conversation",
        "continuation_token",
        "prompt",
    )
    _UNVERIFIED_PROVIDER_TOOL_TYPES: ClassVar[frozenset[str]] = frozenset({
        "code_interpreter",
        "computer_use_preview",
        "file_search",
        "image_generation",
        "mcp",
        "shell",
        "web_search",
        "web_search_preview",
    })

    def __init__(
        self,
        *,
        model: str,
        credential: CodexOAuthCredential | None = None,
        base_url: str = DEFAULT_CODEX_BASE_URL,
        timeout: float = 600.0,
        max_retries: int = 2,
        default_headers: Mapping[str, str] | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
        experimental_provider_tools: Sequence[str] = (),
        **kwargs: Any,
    ) -> None:
        if not model:
            raise ValueError("model must not be empty")

        self._subscription_base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_retries = max_retries
        self._default_headers = {
            key: value
            for key, value in dict(default_headers or {}).items()
            if key.lower() not in self._SENSITIVE_HEADER_NAMES
        }
        enabled_tools = frozenset(experimental_provider_tools)
        unknown_experimental_tools = enabled_tools - self._UNVERIFIED_PROVIDER_TOOL_TYPES
        if unknown_experimental_tools:
            raise ValueError(
                "Unknown experimental provider tool type(s): "
                + ", ".join(sorted(unknown_experimental_tools))
            )
        self._experimental_provider_tools = enabled_tools
        self.credential = credential or CodexOAuthCredential()
        self._http_client = httpx.AsyncClient(
            auth=_CodexOAuthRetryAuth(self.credential),
            timeout=timeout,
            transport=http_transport,
            event_hooks={"response": [_log_failed_response]},
        )
        self._openai_client = AsyncOpenAI(
            api_key=self.credential.get_access_token,
            base_url=self._subscription_base_url + "/",
            default_headers={
                "User-Agent": "codex-maf-adapter/0.3",
                **self._default_headers,
            },
            http_client=self._http_client,
            max_retries=max_retries,
        )

        super().__init__(
            model=model,
            async_client=self._openai_client,
            instruction_role="developer",
            additional_properties={
                "provider": "codex_subscription",
                "service_url": self._subscription_base_url,
            },
            **kwargs,
        )

    def service_url(self) -> str:
        """Return the Codex subscription backend URL."""
        return self._subscription_base_url

    def to_dict(
        self,
        *,
        exclude: set[str] | None = None,
        exclude_none: bool = True,
    ) -> dict[str, Any]:
        """Serialize configuration without persisting OAuth state."""
        result = super().to_dict(exclude=exclude, exclude_none=exclude_none)

        for key in _SERIALIZED_RUNTIME_KEYS:
            result.pop(key, None)

        result.update({
            "base_url": self._subscription_base_url,
            "timeout": self._timeout,
            "max_retries": self._max_retries,
            "default_headers": dict(self._default_headers),
            "experimental_provider_tools": sorted(
                self._experimental_provider_tools
            ),
        })

        if exclude:
            for key in exclude:
                result.pop(key, None)
        if exclude_none:
            result = {key: value for key, value in result.items() if value is not None}
        return result

    @classmethod
    def from_dict(
        cls,
        value: MutableMapping[str, Any],
        /,
        *,
        dependencies: MutableMapping[str, Any] | None = None,
    ) -> CodexSubscriptionChatClient:
        """Restore safe configuration, optionally injecting an OAuth credential."""
        serialized = dict(value)
        for key in _SERIALIZED_AUTH_KEYS | _SERIALIZED_RUNTIME_KEYS:
            serialized.pop(key, None)

        return super().from_dict(serialized, dependencies=dependencies)

    async def _validate_options(
        self,
        options: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate MAF options and enforce this adapter's stateless contract."""
        try:
            validated = await super()._validate_options(options)
        except (ContentError, ValueError):
            raise CodexInvalidOptionError(
                "A chat option was rejected before the Codex request was sent."
            ) from None

        if validated.get("store") is True:
            raise CodexInvalidOptionError(
                "Option 'store' cannot be True: CodexSubscriptionChatClient "
                "is stateless and MAF must own conversation history."
            )
        validated["store"] = False

        for option_name in self._STATELESS_VALUE_OPTIONS:
            if validated.get(option_name) not in (None, "", False):
                raise CodexInvalidOptionError(
                    f"Option '{option_name}' is not supported: "
                    "CodexSubscriptionChatClient is stateless and does not "
                    "use provider-side conversation or stored response state."
                )

        if validated.get("background") is True:
            raise CodexInvalidOptionError(
                "Option 'background' cannot be True: "
                "CodexSubscriptionChatClient is stateless and does not "
                "retain provider-side response state."
            )

        tools = validated.get("tools") or ()
        if isinstance(tools, Mapping):
            tools = (tools,)
        for tool in tools:
            if (
                isinstance(tool, Mapping)
                and tool.get("type") in self._UNVERIFIED_PROVIDER_TOOL_TYPES
                and tool.get("type") not in self._experimental_provider_tools
            ):
                raise CodexInvalidOptionError(
                    f"Provider tool '{tool['type']}' is not enabled: its live "
                    "Codex subscription backend contract has not been verified."
                )

        return validated

    def _handle_request_error(self, ex: Exception) -> NoReturn:
        """Map SDK failures to stable, public categories without leaking payloads."""
        if isinstance(ex, APIConnectionError):
            raise CodexTransientError(
                "Codex backend connection failed.",
            ) from None

        if not isinstance(ex, APIStatusError):
            raise CodexBackendProtocolError(
                "Codex backend returned an unsupported response.",
            ) from None

        status = ex.status_code
        request_id = _safe_request_id(getattr(ex, "request_id", None))
        suffix = f" (HTTP {status}"
        if request_id:
            suffix += f", request-id {request_id}"
        suffix += ")."

        if status in (401, 403):
            raise ChatClientInvalidAuthException(
                "Codex subscription authentication failed after refresh" + suffix,
            ) from None
        if status == 404:
            raise CodexModelUnavailableError(
                "Codex model or endpoint is unavailable" + suffix,
            ) from None
        if status == 429:
            raise CodexRateLimitError(
                "Codex subscription or service rate limit was reached" + suffix,
            ) from None
        if isinstance(ex, BadRequestError):
            body = getattr(ex, "body", None)
            detail = body.get("detail") if isinstance(body, Mapping) else None
            if (
                isinstance(detail, str)
                and self.model in detail
                and "model" in detail.lower()
            ):
                raise CodexModelUnavailableError(
                    "Codex model is unavailable" + suffix,
                ) from None
            error_code = getattr(ex, "code", None)
            if error_code == "content_filter":
                raise ChatClientContentFilterException(
                    "Codex backend rejected content" + suffix,
                ) from None
            raise CodexInvalidOptionError(
                "Codex backend rejected the request or an option" + suffix,
            ) from None
        if status >= 500:
            raise CodexTransientError(
                "Codex backend temporarily failed" + suffix,
            ) from None
        raise CodexBackendProtocolError(
            "Codex backend returned an unsupported error" + suffix,
        ) from None

    def _finalize_response_updates(
        self,
        updates: Sequence[ChatResponseUpdate],
        *,
        response_format: Any | None = None,
    ) -> ChatResponse[Any]:
        """Require a valid terminal SSE event before producing a response."""
        terminal_type: str | None = None
        for update in reversed(updates):
            event_type = getattr(update.raw_representation, "type", None)
            if event_type in {
                "response.completed",
                "response.incomplete",
                "response.failed",
            }:
                terminal_type = event_type
                break

        if terminal_type is None:
            raise CodexBackendProtocolError(
                "Codex backend stream ended without a terminal response event."
            )
        if terminal_type == "response.failed":
            raise CodexBackendProtocolError(
                "Codex backend reported a failed response."
            )

        return super()._finalize_response_updates(
            updates,
            response_format=response_format,
        )

    def _prepare_messages_for_openai(
        self,
        chat_messages: Sequence[Message],
        *,
        request_uses_service_side_storage: bool = True,
    ) -> list[dict[str, Any]]:
        """Convert MAF system instructions to Codex developer messages."""

        prepared = super()._prepare_messages_for_openai(
            chat_messages,
            request_uses_service_side_storage=request_uses_service_side_storage,
        )

        for item in prepared:
            if (
                item.get("type") == "message"
                and item.get("role") == "system"
            ):
                item["role"] = "developer"
            for content in item.get("content", ()):
                if (
                    content.get("type") == "input_file"
                    and content.get("file_data")
                    and not content.get("filename")
                ):
                    content["filename"] = "input.bin"

        return prepared

    def get_response(
        self,
        messages: Sequence[Message],
        *,
        stream: bool = False,
        **kwargs: Any,
    ) -> Awaitable[ChatResponse] | CodexResponseStream:
        """Return an adapter-closeable stream for public streaming calls."""
        result = super().get_response(messages, stream=stream, **kwargs)
        if stream:
            if not isinstance(result, ResponseStream):
                raise CodexBackendProtocolError(
                    "MAF did not return a response stream for a streaming call."
                )
            if isinstance(result, CodexResponseStream):
                return result
            return CodexResponseStream(result)
        return cast(Awaitable[ChatResponse], result)

    def _inner_get_response(
        self,
        *,
        messages: Sequence[Message],
        options: Mapping[str, Any],
        stream: bool = False,
        **kwargs: Any,
    ) -> (
        Awaitable[ChatResponse]
        | ResponseStream[ChatResponseUpdate, ChatResponse]
    ):
        """Always use the Codex backend's required streaming transport."""

        response_stream = cast(
            ResponseStream[ChatResponseUpdate, ChatResponse],
            super()._inner_get_response(
                messages=messages,
                options=options,
                stream=True,
                **kwargs,
            ),
        )

        if stream:
            return response_stream

        async def collect_response() -> ChatResponse:
            async for _ in response_stream:
                pass

            return await response_stream.get_final_response()

        return collect_response()

    async def __aenter__(self) -> CodexSubscriptionChatClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        logger.debug(
            "Closing Codex subscription chat client.",
            extra={
                "event": "codex.client.closing",
                "provider": "codex_subscription",
                "model": self.model,
            },
        )
        try:
            await self._openai_client.close()
        except Exception:
            logger.error(
                "Failed to close Codex subscription chat client.",
                extra={
                    "event": "codex.client.close_failed",
                    "provider": "codex_subscription",
                    "model": self.model,
                },
            )
            raise
