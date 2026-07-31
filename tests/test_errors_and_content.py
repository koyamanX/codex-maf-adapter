import unittest
from typing import Any

import httpx
from agent_framework import Content, Message
from agent_framework.exceptions import (
    ChatClientContentFilterException,
    ChatClientInvalidAuthException,
    ChatClientInvalidRequestException,
)
from openai._base_client import get_platform

from codex_maf_adapter import (
    CodexInvalidOptionError,
    CodexModelUnavailableError,
    CodexRateLimitError,
    CodexSubscriptionChatClient,
    CodexTransientError,
)


class _Credential:
    async def get_access_token(self) -> str:
        return "secret-test-token"

    async def get_account_id(self) -> str:
        return "test-account"

    async def refresh_after_rejection(self, rejected_access_token: str) -> bool:
        return False


class ErrorClassificationTests(unittest.IsolatedAsyncioTestCase):
    def _client(
        self,
        status: int,
        *,
        code: str | None = None,
        detail: str | None = None,
        request_id: str = "req_safe_123",
    ) -> CodexSubscriptionChatClient:
        async def handler(request: httpx.Request) -> httpx.Response:
            error: dict[str, Any] = {
                "message": "sensitive backend detail",
                "type": "request_error",
            }
            if code:
                error["code"] = code
            body: dict[str, Any] = {"error": error}
            if detail is not None:
                body = {"detail": detail}
            return httpx.Response(
                status,
                json=body,
                headers={"x-request-id": request_id},
            )

        client = CodexSubscriptionChatClient(
            model="test-model",
            credential=_Credential(),  # type: ignore[arg-type]
            base_url="https://example.test/codex",
            max_retries=0,
            http_transport=httpx.MockTransport(handler),
        )
        client._openai_client._platform = get_platform()
        return client

    async def _assert_public_error(
        self,
        status: int,
        expected: type[Exception],
        *,
        code: str | None = None,
    ) -> None:
        client = self._client(status, code=code)
        try:
            with self.assertRaises(expected) as caught:
                await client.get_response([Message("user", ["hello"])])
        finally:
            await client.aclose()
        message = str(caught.exception)
        self.assertIn(f"HTTP {status}", message)
        self.assertIn("req_safe_123", message)
        self.assertNotIn("sensitive backend detail", message)
        self.assertNotIn("secret-test-token", message)
        self.assertIsNone(caught.exception.__cause__)

    async def test_auth_failure_after_retry_is_classified(self) -> None:
        await self._assert_public_error(401, ChatClientInvalidAuthException)

    async def test_forbidden_after_retry_is_classified(self) -> None:
        await self._assert_public_error(403, ChatClientInvalidAuthException)

    async def test_model_unavailable_is_classified(self) -> None:
        await self._assert_public_error(404, CodexModelUnavailableError)

    async def test_model_unavailable_detail_on_400_is_classified(self) -> None:
        client = self._client(
            400,
            detail="The model test-model is not available.",
        )
        try:
            with self.assertRaises(CodexModelUnavailableError):
                await client.get_response([Message("user", ["hello"])])
        finally:
            await client.aclose()

    async def test_rate_or_subscription_limit_is_classified(self) -> None:
        await self._assert_public_error(429, CodexRateLimitError)

    async def test_invalid_request_is_classified(self) -> None:
        await self._assert_public_error(
            400,
            CodexInvalidOptionError,
            code="invalid_parameter",
        )

    async def test_content_filter_is_classified(self) -> None:
        await self._assert_public_error(
            400,
            ChatClientContentFilterException,
            code="content_filter",
        )

    async def test_server_failure_is_transient(self) -> None:
        await self._assert_public_error(503, CodexTransientError)

    async def test_unsafe_request_id_is_not_exposed(self) -> None:
        client = self._client(404, request_id="secret request detail")
        try:
            with self.assertRaises(CodexModelUnavailableError) as caught:
                await client.get_response([Message("user", ["hello"])])
        finally:
            await client.aclose()
        self.assertNotIn("secret request detail", str(caught.exception))


class ProviderBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_base_supported_image_and_file_content_remain_wireable(self) -> None:
        client = CodexSubscriptionChatClient(
            model="test-model",
            credential=_Credential(),  # type: ignore[arg-type]
            base_url="https://example.test/codex",
        )
        try:
            prepared = client._prepare_messages_for_openai([
                Message(
                    "user",
                    [
                        Content.from_data(b"image", "image/png"),
                        Content.from_data(b"file", "application/pdf"),
                    ],
                )
            ])
            wire_content = prepared[0]["content"]
            self.assertEqual(
                [item["type"] for item in wire_content],
                ["input_image", "input_file"],
            )
            self.assertEqual(wire_content[1]["filename"], "input.bin")
        finally:
            await client.aclose()

    async def test_unverified_provider_tools_are_rejected_early(self) -> None:
        client = CodexSubscriptionChatClient(
            model="test-model",
            credential=_Credential(),  # type: ignore[arg-type]
            base_url="https://example.test/codex",
        )
        try:
            for tool_type in ("web_search_preview", "file_search", "mcp"):
                with self.subTest(tool_type=tool_type):
                    with self.assertRaisesRegex(
                        ChatClientInvalidRequestException,
                        "has not been verified",
                    ):
                        await client._validate_options({
                            "tools": [{"type": tool_type}]
                        })
        finally:
            await client.aclose()

    def test_provider_tool_factories_create_maf_mappings(self) -> None:
        self.assertEqual(
            CodexSubscriptionChatClient.get_web_search_tool(),
            {"type": "web_search"},
        )
        self.assertEqual(
            CodexSubscriptionChatClient.get_image_generation_tool(),
            {"type": "image_generation"},
        )
        self.assertEqual(
            CodexSubscriptionChatClient.get_code_interpreter_tool(),
            {
                "type": "code_interpreter",
                "container": {"type": "auto"},
            },
        )

    async def test_explicit_experimental_tool_allowlist_is_narrow(self) -> None:
        client = CodexSubscriptionChatClient(
            model="test-model",
            credential=_Credential(),  # type: ignore[arg-type]
            base_url="https://example.test/codex",
            experimental_provider_tools=("web_search_preview",),
        )
        try:
            validated = await client._validate_options({
                "tools": [{"type": "web_search_preview"}]
            })
            self.assertEqual(
                validated["tools"][0]["type"],
                "web_search_preview",
            )
            with self.assertRaises(ChatClientInvalidRequestException):
                await client._validate_options({
                    "tools": [{"type": "file_search"}]
                })
            serialized = client.to_dict()
            self.assertEqual(
                serialized["experimental_provider_tools"],
                ["web_search_preview"],
            )
            self.assertNotIn("credential", serialized)
        finally:
            await client.aclose()

    def test_unknown_experimental_tool_name_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown experimental"):
            CodexSubscriptionChatClient(
                model="test-model",
                credential=_Credential(),  # type: ignore[arg-type]
                experimental_provider_tools=("made_up_tool",),
            )
