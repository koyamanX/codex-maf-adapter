import asyncio
import json
import unittest
from typing import Any

import httpx
from agent_framework import Agent, Message, tool
from openai._base_client import get_platform

from codex_maf_adapter import CodexSubscriptionChatClient


class _MemoryCredential:
    async def get_access_token(self) -> str:
        return "memory-token"

    async def get_account_id(self) -> str:
        return "memory-account"

    async def refresh_after_rejection(self, rejected_access_token: str) -> bool:
        return False


def _sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()


def _function_response(call_id: str, name: str, arguments: str) -> bytes:
    item = {
        "id": f"fc_{call_id}",
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }
    response = {
        "id": f"resp_{call_id}",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "test-model",
        "output": [item],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1,
        "top_p": 1,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    return _sse(
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": {**item, "arguments": ""}},
        {
            "type": "response.function_call_arguments.delta",
            "item_id": item["id"],
            "output_index": 0,
            "delta": arguments,
        },
        {
            "type": "response.function_call_arguments.done",
            "item_id": item["id"],
            "output_index": 0,
            "arguments": arguments,
        },
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": response},
    )


def _text_response(text: str) -> bytes:
    item = {
        "id": "msg_final",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    response = {
        "id": "resp_final",
        "object": "response",
        "created_at": 2,
        "status": "completed",
        "model": "test-model",
        "output": [item],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1,
        "top_p": 1,
        "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
    }
    return _sse(
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": {**item, "content": []}},
        {
            "type": "response.content_part.added",
            "item_id": item["id"],
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        },
        {
            "type": "response.output_text.delta",
            "item_id": item["id"],
            "output_index": 0,
            "content_index": 0,
            "delta": text,
        },
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": response},
    )


def _parallel_function_response() -> bytes:
    items = [
        {
            "id": "fc_first",
            "type": "function_call",
            "call_id": "call_first",
            "name": "multiply",
            "arguments": '{"left":2,"right":3}',
            "status": "completed",
        },
        {
            "id": "fc_second",
            "type": "function_call",
            "call_id": "call_second",
            "name": "multiply",
            "arguments": '{"left":4,"right":5}',
            "status": "completed",
        },
    ]
    response = {
        "id": "resp_parallel",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "test-model",
        "output": items,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1,
        "top_p": 1,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    events: list[dict[str, Any]] = [
        {
            "type": "response.created",
            "response": {**response, "status": "in_progress", "output": []},
        },
    ]
    for output_index, item in enumerate(items):
        events.extend([
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": {**item, "arguments": ""},
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": item["id"],
                "output_index": output_index,
                "delta": item["arguments"],
            },
            {
                "type": "response.function_call_arguments.done",
                "item_id": item["id"],
                "output_index": output_index,
                "arguments": item["arguments"],
            },
            {
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": item,
            },
        ])
    events.append({"type": "response.completed", "response": response})
    return _sse(*events)


class ToolCallingIntegrationTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_agent_executes_function_and_sends_stateless_full_history(self) -> None:
        bodies: list[dict[str, Any]] = []
        headers: list[httpx.Headers] = []
        invocations: list[tuple[str, int]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(await request.aread()))
            headers.append(request.headers)
            body = _function_response("call_weather", "weather", '{"city":"Tokyo","days":2}')
            if len(bodies) == 2:
                body = _text_response("Tokyo is sunny.")
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

        @tool
        async def weather(city: str, days: int) -> str:
            """Return a forecast."""
            invocations.append((city, days))
            return "sunny"

        client = self._client(handler)
        agent = Agent(
            client=client,
            instructions="Use weather when asked.",
            tools=[weather],
            default_options={"store": False},
        )
        try:
            result = await agent.run("Forecast Tokyo for two days.")
        finally:
            await client.aclose()

        self.assertEqual(result.text, "Tokyo is sunny.")
        self.assertEqual(invocations, [("Tokyo", 2)])
        self.assertEqual(len(bodies), 2)
        self.assertEqual(headers[0]["authorization"], "Bearer memory-token")
        self.assertEqual(headers[0]["chatgpt-account-id"], "memory-account")
        self.assertEqual(headers[0]["originator"], "microsoft-agent-framework")
        self.assertFalse(bodies[0]["store"])
        self.assertTrue(bodies[0]["stream"])
        tool_spec = bodies[0]["tools"][0]
        self.assertEqual(tool_spec["name"], "weather")
        self.assertEqual(tool_spec["parameters"]["required"], ["city", "days"])
        second_input = bodies[1]["input"]
        self.assertEqual(second_input[0]["role"], "developer")
        self.assertEqual(second_input[1]["role"], "user")
        self.assertEqual(second_input[2]["type"], "function_call")
        self.assertEqual(second_input[2]["arguments"], '{"city":"Tokyo","days":2}')
        self.assertEqual(second_input[3], {
            "type": "function_call_output",
            "call_id": "call_weather",
            "output": "sunny",
        })

    async def test_unknown_function_call_is_converted_without_an_agent_loop(self) -> None:
        request_count = 0
        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal request_count
            request_count += 1
            return httpx.Response(
                200,
                content=_function_response("call_unknown", "not_registered", '{"value":3}'),
                headers={"content-type": "text/event-stream"},
            )

        client = self._client(handler)
        try:
            response = await client.get_response(
                [Message("user", ["Invoke the unknown function."])],
                options={"store": False},
            )
        finally:
            await client.aclose()

        self.assertEqual(request_count, 1)
        content = response.messages[0].contents[0]
        self.assertEqual(content.type, "function_call")
        self.assertEqual(content.name, "not_registered")
        self.assertEqual(content.call_id, "call_unknown")
        self.assertEqual(content.arguments, '{"value":3}')

    async def test_parallel_function_calls_execute_and_send_corresponding_outputs(
        self,
    ) -> None:
        bodies: list[dict[str, Any]] = []
        invocations: list[tuple[int, int]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(await request.aread()))
            body = (
                _parallel_function_response()
                if len(bodies) == 1
                else _text_response("Both products are ready.")
            )
            return httpx.Response(
                200,
                content=body,
                headers={"content-type": "text/event-stream"},
            )

        @tool
        async def multiply(left: int, right: int) -> int:
            """Multiply two integers."""
            invocations.append((left, right))
            return left * right

        client = self._client(handler)
        agent = Agent(
            client=client,
            tools=[multiply],
            default_options={
                "store": False,
                "allow_multiple_tool_calls": True,
                "parallel_tool_calls": True,
            },
        )
        try:
            result = await asyncio.wait_for(
                agent.run("Multiply 2 by 3 and 4 by 5."),
                timeout=2,
            )
        finally:
            await client.aclose()

        self.assertEqual(result.text, "Both products are ready.")
        self.assertCountEqual(invocations, [(2, 3), (4, 5)])
        self.assertEqual(len(bodies), 2)
        self.assertTrue(bodies[0]["parallel_tool_calls"])

        calls = [
            item for item in bodies[1]["input"]
            if item["type"] == "function_call"
        ]
        outputs = [
            item for item in bodies[1]["input"]
            if item["type"] == "function_call_output"
        ]
        self.assertEqual(
            [(item["call_id"], item["arguments"]) for item in calls],
            [
                ("call_first", '{"left":2,"right":3}'),
                ("call_second", '{"left":4,"right":5}'),
            ],
        )
        self.assertEqual(
            {item["call_id"]: item["output"] for item in outputs},
            {"call_first": "6", "call_second": "20"},
        )

    async def test_tool_exception_stops_at_framework_limit(self) -> None:
        request_count = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal request_count
            request_count += 1
            return httpx.Response(
                200,
                content=_function_response(f"call_{request_count}", "explode", "{}"),
                headers={"content-type": "text/event-stream"},
            )

        @tool(max_invocation_exceptions=1)
        async def explode() -> str:
            """Always fail."""
            raise RuntimeError("boom")

        client = self._client(
            handler,
            function_invocation_configuration={
                "max_iterations": 2,
                "max_consecutive_errors_per_request": 1,
            },
        )
        try:
            result = await Agent(client=client, tools=[explode]).run("Fail.")
        finally:
            await client.aclose()
        self.assertEqual(request_count, 3)
        self.assertTrue(result.messages)
