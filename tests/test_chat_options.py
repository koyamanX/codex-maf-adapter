import unittest
from unittest.mock import AsyncMock

from agent_framework import Message
from agent_framework.exceptions import ChatClientInvalidRequestException

from codex_maf_adapter import CodexSubscriptionChatClient


class CodexSubscriptionChatOptionsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.client = CodexSubscriptionChatClient(
            model="test-model",
            base_url="https://example.test/codex/",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()

    async def test_store_true_is_rejected_by_public_request_path(self) -> None:
        with self.assertRaisesRegex(
            ChatClientInvalidRequestException,
            r"'store'.*stateless",
        ):
            await self.client.get_response(
                [Message("user", ["hello"])],
                options={"store": True},
            )

    async def test_provider_side_state_options_are_rejected(self) -> None:
        stateful_options = {
            "conversation_id": "conversation-1",
            "previous_response_id": "response-1",
            "conversation": {"id": "conversation-1"},
            "continuation_token": {"response_id": "response-1"},
            "prompt": {"id": "prompt-1"},
            "background": True,
        }

        for option_name, value in stateful_options.items():
            with self.subTest(option_name=option_name):
                with self.assertRaisesRegex(
                    ChatClientInvalidRequestException,
                    rf"'{option_name}'.*stateless",
                ):
                    await self.client._validate_options({option_name: value})

    async def test_empty_stateless_options_and_normal_text_options_pass(self) -> None:
        options = {
            "store": False,
            "conversation_id": "",
            "previous_response_id": None,
            "conversation": None,
            "continuation_token": None,
            "prompt": None,
            "background": False,
            "temperature": 0.4,
            "max_tokens": 128,
        }

        validated = await self.client._validate_options(options)

        self.assertFalse(validated["store"])
        self.assertEqual(validated["temperature"], 0.4)
        self.assertEqual(validated["max_tokens"], 128)

    async def test_omitted_store_is_normalized_to_false(self) -> None:
        validated = await self.client._validate_options({})

        self.assertIs(validated["store"], False)

    async def test_prepare_request_calls_base_validation_before_preparation(
        self,
    ) -> None:
        self.client._prepare_options = AsyncMock(return_value={})  # type: ignore[method-assign]

        with self.assertRaises(ChatClientInvalidRequestException):
            await self.client._prepare_request(
                [Message("user", ["hello"])],
                {"conversation_id": "provider-state"},
            )

        self.client._prepare_options.assert_not_awaited()
