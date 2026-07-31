import json
import unittest

import httpx
from agent_framework import Content, Message, ResponseStream
from openai._base_client import get_platform

from codex_maf_adapter import CodexResponseStream, CodexSubscriptionChatClient


class _Credential:
    async def get_access_token(self) -> str:
        return "test-token"

    async def get_account_id(self) -> str:
        return "test-account"

    async def refresh_after_rejection(self, rejected_access_token: str) -> bool:
        return False


def _sse(event: dict[str, object]) -> bytes:
    return b"data: " + json.dumps(event).encode() + b"\n\n"


class StreamingAndContentBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.client = CodexSubscriptionChatClient(
            model="test-model",
            base_url="https://example.test/codex",
            max_retries=0,
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()

    def test_system_message_is_converted_to_developer_on_the_wire(self) -> None:
        prepared = self.client._prepare_messages_for_openai([
            Message("system", ["instructions"]),
            Message("user", ["question"]),
        ])
        self.assertEqual(prepared[0]["role"], "developer")
        self.assertEqual(prepared[1]["role"], "user")

    def test_encrypted_reasoning_is_available_for_stateless_replay(self) -> None:
        prepared = self.client._prepare_messages_for_openai(
            [
                Message(
                    "assistant",
                    [
                        Content.from_text_reasoning(
                            id="reason_1",
                            protected_data="encrypted-reasoning",
                        )
                    ],
                ),
                Message("user", ["continue"]),
            ],
            request_uses_service_side_storage=False,
        )
        self.assertEqual(prepared[0]["type"], "reasoning")
        self.assertEqual(prepared[0]["encrypted_content"], "encrypted-reasoning")

    def test_adapter_stream_adds_close_without_patching_maf(self) -> None:
        self.assertFalse(hasattr(ResponseStream, "aclose"))
        self.assertTrue(hasattr(CodexResponseStream, "aclose"))

    async def test_text_delta_and_completed_with_mock_transport(self) -> None:
        body: dict[str, object] = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            body.update(json.loads(await request.aread()))
            completed = {
                "type": "response.completed",
                "sequence_number": 2,
                "response": {
                    "id": "resp_test",
                    "created_at": 1.0,
                    "model": "test-model",
                    "object": "response",
                    "output": [],
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "status": "completed",
                },
            }
            delta = {
                "type": "response.output_text.delta",
                "content_index": 0,
                "delta": "hello",
                "item_id": "msg_1",
                "logprobs": [],
                "output_index": 0,
                "sequence_number": 1,
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse(delta) + _sse(completed) + b"data: [DONE]\n\n",
            )

        client = CodexSubscriptionChatClient(
            model="test-model",
            base_url="https://example.test/codex",
            credential=_Credential(),  # type: ignore[arg-type]
            http_transport=httpx.MockTransport(handler),
            max_retries=0,
        )
        try:
            client._openai_client._platform = get_platform()
            stream = client.get_response([Message("user", ["hello"])], stream=True)
            self.assertIsInstance(stream, ResponseStream)
            updates = [update async for update in stream]
            final = await stream.get_final_response()
            self.assertEqual(updates[0].text, "hello")
            self.assertEqual(final.text, "hello")
            self.assertTrue(body["stream"])
        finally:
            await client.aclose()

    async def test_aclose_and_context_manager_double_close_are_safe(self) -> None:
        async with self.client:
            pass
        await self.client.aclose()
        self.assertTrue(self.client._http_client.is_closed)


if __name__ == "__main__":
    unittest.main()
