import asyncio
import json
import unittest
from typing import Any

import httpx
from agent_framework import Message
from openai._base_client import get_platform

from codex_maf_adapter import CodexSubscriptionChatClient
from codex_maf_adapter import CodexBackendProtocolError, CodexTransientError


class _MemoryCredential:
    async def get_access_token(self) -> str:
        return "memory-token"

    async def get_account_id(self) -> str:
        return "memory-account"

    async def refresh_after_rejection(self, rejected_access_token: str) -> bool:
        return False


def _event(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


def _created() -> dict[str, Any]:
    return {
        "type": "response.created",
        "response": {
            "id": "resp_stream",
            "object": "response",
            "created_at": 1,
            "status": "in_progress",
            "model": "test-model",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "metadata": {},
            "temperature": 1,
            "top_p": 1,
            "usage": None,
        },
    }


class _Chunks(httpx.AsyncByteStream):
    def __init__(
        self,
        chunks: list[bytes],
        *,
        failure: Exception | None = None,
    ) -> None:
        self.chunks = chunks
        self.failure = failure
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.failure is not None:
            raise self.failure

    async def aclose(self) -> None:
        self.closed = True


class StreamFailureTests(unittest.IsolatedAsyncioTestCase):
    def _client(
        self,
        handler: Any,
        **kwargs: Any,
    ) -> CodexSubscriptionChatClient:
        client = CodexSubscriptionChatClient(
            model="test-model",
            credential=_MemoryCredential(),  # type: ignore[arg-type]
            base_url="https://example.test/codex",
            max_retries=0,
            http_transport=httpx.MockTransport(handler),
            **kwargs,
        )
        client._openai_client._platform = get_platform()
        return client

    async def _assert_request_fails(
        self,
        handler: Any,
        *,
        timeout: float = 2,
        client_kwargs: dict[str, Any] | None = None,
    ) -> Exception:
        client = self._client(handler, **(client_kwargs or {}))
        try:
            with self.assertRaises(Exception) as captured:
                await asyncio.wait_for(
                    client.get_response(
                        [Message("user", ["hello"])],
                        options={"store": False},
                    ),
                    timeout=timeout,
                )
            self.assertNotIsInstance(captured.exception, asyncio.TimeoutError)
            return captured.exception
        finally:
            await asyncio.wait_for(client.aclose(), timeout=timeout)

    async def test_sse_read_error_propagates_without_hanging(self) -> None:
        stream = _Chunks(
            [_event(_created())],
            failure=httpx.ReadError("connection reset"),
        )

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                stream=stream,
                headers={"content-type": "text/event-stream"},
            )

        error = await self._assert_request_fails(handler)
        self.assertIsInstance(error, CodexBackendProtocolError)
        self.assertIsNone(error.__cause__)
        self.assertTrue(stream.closed)

    async def test_empty_eof_and_missing_final_event_do_not_hang(self) -> None:
        for chunks in ([], [_event(_created())]):
            with self.subTest(chunks=len(chunks)):
                stream = _Chunks(chunks)

                async def handler(request: httpx.Request) -> httpx.Response:
                    return httpx.Response(
                        200,
                        stream=stream,
                        headers={"content-type": "text/event-stream"},
                    )

                error = await self._assert_request_fails(handler)
                self.assertIsInstance(error, CodexBackendProtocolError)
                self.assertTrue(stream.closed)

    async def test_response_failed_and_incomplete_do_not_hang(self) -> None:
        failed = {
            **_created()["response"],
            "status": "failed",
            "error": {"code": "server_error", "message": "backend failed"},
        }
        incomplete = {
            **_created()["response"],
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
        }
        terminals = (
            ({"type": "response.failed", "response": failed}, True),
            ({"type": "response.incomplete", "response": incomplete}, False),
        )
        for terminal, should_fail in terminals:
            with self.subTest(event=terminal["type"]):
                stream = _Chunks([_event(_created()), _event(terminal)])

                async def handler(request: httpx.Request) -> httpx.Response:
                    return httpx.Response(
                        200,
                        stream=stream,
                        headers={"content-type": "text/event-stream"},
                    )

                if should_fail:
                    error = await self._assert_request_fails(handler)
                    self.assertIsInstance(error, CodexBackendProtocolError)
                else:
                    client = self._client(handler)
                    try:
                        response = await asyncio.wait_for(
                            client.get_response(
                                [Message("user", ["hello"])],
                                options={"store": False},
                            ),
                            timeout=2,
                        )
                        self.assertEqual(response.text, "")
                    finally:
                        await asyncio.wait_for(client.aclose(), timeout=2)
                self.assertTrue(stream.closed)

    async def test_transport_timeout_and_connect_error_do_not_hang(self) -> None:
        for error in (
            httpx.ReadTimeout("read timed out"),
            httpx.ConnectError("connection failed"),
        ):
            with self.subTest(error=type(error).__name__):
                async def handler(
                    request: httpx.Request,
                    failure: Exception = error,
                ) -> httpx.Response:
                    raise failure

                raised = await self._assert_request_fails(handler)
                self.assertIsInstance(raised, CodexTransientError)
                self.assertIsNone(raised.__cause__)

    async def test_breaking_stream_then_closing_client_releases_response(self) -> None:
        delta = {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "partial",
        }
        stream_body = _Chunks([_event(_created()), _event(delta)])

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                stream=stream_body,
                headers={"content-type": "text/event-stream"},
            )

        client = self._client(handler)
        response_stream = client.get_response(
            [Message("user", ["hello"])],
            stream=True,
            options={"store": False},
        )
        try:
            async for _ in response_stream:
                break
            with self.assertRaises(CodexBackendProtocolError):
                await response_stream.aclose()
            await response_stream.aclose()
        finally:
            await asyncio.wait_for(client.aclose(), timeout=2)
        self.assertTrue(stream_body.closed)

    async def test_aclose_is_idempotent_even_after_transport_failure(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline")

        client = self._client(handler)
        with self.assertRaises(Exception):
            await asyncio.wait_for(
                client.get_response(
                    [Message("user", ["hello"])],
                    options={"store": False},
                ),
                timeout=2,
            )
        await asyncio.wait_for(client.aclose(), timeout=2)
        await asyncio.wait_for(client.aclose(), timeout=2)
