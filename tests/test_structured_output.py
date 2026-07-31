import json
import unittest
from typing import Any

import httpx
from agent_framework import Message
from agent_framework.exceptions import ChatClientException
from openai._base_client import get_platform
from pydantic import BaseModel

from codex_maf_adapter import CodexSubscriptionChatClient


class _MemoryCredential:
    async def get_access_token(self) -> str:
        return "test-token"

    async def get_account_id(self) -> str:
        return "test-account"

    async def refresh_after_rejection(self, rejected_access_token: str) -> bool:
        return False


class _Answer(BaseModel):
    answer: str
    confidence: int


def _completed_sse(text: str) -> bytes:
    response = {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": "test-model",
        "output": [
            {
                "id": "msg_test",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                        "annotations": [],
                        "logprobs": [],
                    }
                ],
            }
        ],
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "store": False,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 1,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 1,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 2,
        },
    }
    item = response["output"][0]
    part = item["content"][0]
    events = [
        {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress", "output": []}},
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {**item, "status": "in_progress", "content": []},
        },
        {
            "type": "response.content_part.added",
            "sequence_number": 2,
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "part": {**part, "text": ""},
        },
        {
            "type": "response.output_text.delta",
            "sequence_number": 3,
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "delta": text,
            "logprobs": [],
        },
        {
            "type": "response.output_text.done",
            "sequence_number": 4,
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "text": text,
            "logprobs": [],
        },
        {
            "type": "response.content_part.done",
            "sequence_number": 5,
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "part": part,
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 6,
            "output_index": 0,
            "item": item,
        },
        {"type": "response.completed", "sequence_number": 7, "response": response},
    ]
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


class StructuredOutputTests(unittest.IsolatedAsyncioTestCase):
    def _client(self, handler: Any) -> CodexSubscriptionChatClient:
        credential = _MemoryCredential()
        client = CodexSubscriptionChatClient(
            model="test-model",
            credential=credential,  # type: ignore[arg-type]
            base_url="https://example.test/codex/",
            max_retries=0,
            http_transport=httpx.MockTransport(handler),
        )
        # Avoid the OpenAI SDK's first-request asyncio.to_thread(get_platform)
        # path, whose executor shutdown hangs under the Python 3.14 test runtime.
        client._openai_client._platform = get_platform()
        self.addAsyncCleanup(client.aclose)
        return client

    async def test_mapping_response_format_is_sent_as_text_format(self) -> None:
        captured: dict[str, Any] = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(await request.aread()))
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_completed_sse('{"answer":"yes","confidence":9}'),
            )

        schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": _Answer.model_json_schema(),
                "strict": True,
            },
        }
        response = await self._client(handler).get_response(
            [Message("user", ["Answer"])],
            options={"response_format": schema},
        )

        self.assertEqual(
            captured["text"]["format"],
            {
                "type": "json_schema",
                "name": "answer",
                "schema": _Answer.model_json_schema(),
                "strict": True,
            },
        )
        self.assertEqual(response.text, '{"answer":"yes","confidence":9}')

    async def test_pydantic_format_parses_for_forced_streaming_non_stream_call(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            payload = json.loads(await request.aread())
            self.assertTrue(payload["stream"])
            self.assertEqual(payload["text"]["format"]["type"], "json_schema")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_completed_sse('{"answer":"yes","confidence":9}'),
            )

        response = await self._client(handler).get_response(
            [Message("user", ["Answer"])],
            options={"response_format": _Answer},
        )

        self.assertEqual(calls, 1)
        self.assertEqual(response.value, _Answer(answer="yes", confidence=9))

    async def test_pydantic_format_parses_stream_final_response(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_completed_sse('{"answer":"streamed","confidence":7}'),
            )

        stream = self._client(handler).get_response(
            [Message("user", ["Answer"])],
            stream=True,
            options={"response_format": _Answer},
        )
        updates = [update async for update in stream]
        response = await stream.get_final_response()

        self.assertTrue(updates)
        self.assertEqual(
            response.value,
            _Answer(answer="streamed", confidence=7),
        )

    async def test_invalid_json_fails_without_hanging(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_completed_sse("{not-json"),
            )

        with self.assertRaises((ChatClientException, ValueError)):
            await self._client(handler).get_response(
                [Message("user", ["Answer"])],
                options={"response_format": _Answer},
            )

    async def test_schema_mismatch_fails_without_hanging(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_completed_sse('{"answer":"missing confidence"}'),
            )

        with self.assertRaises((ChatClientException, ValueError)):
            await self._client(handler).get_response(
                [Message("user", ["Answer"])],
                options={"response_format": _Answer},
            )
