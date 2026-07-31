import asyncio
import unittest
from pathlib import Path

import httpx

from codex_maf_adapter import CodexOAuthCredential, CodexSubscriptionChatClient
from codex_maf_adapter.chat_client import _CodexOAuthRetryAuth


class _MemoryCredential:
    def __init__(self) -> None:
        self.token = "old-token"
        self.account_id = "old-account"
        self.refresh_count = 0
        self._lock = asyncio.Lock()

    async def get_access_token(self) -> str:
        return self.token

    async def get_account_id(self) -> str:
        return self.account_id

    async def refresh_after_rejection(self, rejected_access_token: str) -> bool:
        async with self._lock:
            if self.token != rejected_access_token:
                return False
            self.refresh_count += 1
            self.token = "new-token"
            self.account_id = "new-account"
            return True


class CodexOAuthRetryAuthTests(unittest.IsolatedAsyncioTestCase):
    async def _request(
        self,
        handler,
        *,
        credential: _MemoryCredential | None = None,
        body: bytes = b'{"stream":true}',
    ):
        credential = credential or _MemoryCredential()
        async with httpx.AsyncClient(
            auth=_CodexOAuthRetryAuth(credential),  # type: ignore[arg-type]
            transport=httpx.MockTransport(handler),
        ) as client:
            response = await client.post("https://example.test/responses", content=body)
        return response, credential

    async def test_success_does_not_refresh(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200)

        response, credential = await self._request(handler)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls, 1)
        self.assertEqual(credential.refresh_count, 0)

    async def test_401_refreshes_headers_and_replays_identical_body(self) -> None:
        requests: list[tuple[str, str, bytes]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append((
                request.headers["Authorization"],
                request.headers["ChatGPT-Account-Id"],
                await request.aread(),
            ))
            return httpx.Response(401 if len(requests) == 1 else 200)

        with self.assertLogs(
            "codex_maf_adapter.chat_client",
            level="WARNING",
        ) as captured:
            response, credential = await self._request(handler)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(credential.refresh_count, 1)
        self.assertIn("HTTP 401", captured.output[0])
        self.assertNotIn("old-token", captured.output[0])
        self.assertNotIn("new-token", captured.output[0])
        self.assertEqual(
            requests,
            [
                ("Bearer old-token", "old-account", b'{"stream":true}'),
                ("Bearer new-token", "new-account", b'{"stream":true}'),
            ],
        )

    async def test_403_is_retried_after_refresh(self) -> None:
        statuses = iter((403, 200))

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(next(statuses))

        response, credential = await self._request(handler)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(credential.refresh_count, 1)

    async def test_second_authentication_rejection_is_not_retried(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(401)

        response, credential = await self._request(handler)
        self.assertEqual(response.status_code, 401)
        self.assertEqual(calls, 2)
        self.assertEqual(credential.refresh_count, 1)

    async def test_concurrent_rejections_refresh_only_once(self) -> None:
        credential = _MemoryCredential()
        old_requests = 0
        both_rejected = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal old_requests
            if request.headers["Authorization"] == "Bearer old-token":
                old_requests += 1
                if old_requests == 2:
                    both_rejected.set()
                await both_rejected.wait()
                return httpx.Response(401)
            return httpx.Response(200)

        async with httpx.AsyncClient(
            auth=_CodexOAuthRetryAuth(credential),  # type: ignore[arg-type]
            transport=httpx.MockTransport(handler),
        ) as client:
            first, second = await asyncio.gather(
                client.post("https://example.test/responses", content=b"one"),
                client.post("https://example.test/responses", content=b"two"),
            )

        self.assertEqual((first.status_code, second.status_code), (200, 200))
        self.assertEqual(credential.refresh_count, 1)


class CodexSubscriptionChatClientTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.client = CodexSubscriptionChatClient(
            model="test-model",
            base_url="https://example.test/codex/",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()

    def test_service_url_returns_normalized_backend_url(self) -> None:
        self.assertEqual(
            self.client.service_url(),
            "https://example.test/codex",
        )

    async def test_dict_round_trip_restores_safe_configuration(self) -> None:
        client = CodexSubscriptionChatClient(
            model="round-trip-model",
            base_url="https://example.test/codex///",
            timeout=42.5,
            max_retries=7,
            default_headers={"X-Test-Header": "safe-value"},
        )
        restored = None
        try:
            serialized = client.to_dict()
            restored = CodexSubscriptionChatClient.from_dict(serialized)

            self.assertEqual(restored.model, "round-trip-model")
            self.assertEqual(restored.service_url(), "https://example.test/codex")
            self.assertEqual(restored._timeout, 42.5)
            self.assertEqual(restored._max_retries, 7)
            self.assertEqual(
                restored._default_headers,
                {"X-Test-Header": "safe-value"},
            )
        finally:
            await client.aclose()
            if restored is not None:
                await restored.aclose()

    async def test_json_round_trip_does_not_serialize_authentication_state(
        self,
    ) -> None:
        secret = "do-not-serialize-access-or-refresh-token"
        credential = CodexOAuthCredential(codex_home=Path("/tmp/private-codex-home"))
        client = CodexSubscriptionChatClient(
            model="json-model",
            credential=credential,
            base_url="https://example.test/codex/",
            default_headers={
                "X-Safe": "kept",
                "Authorization": f"Bearer {secret}",
                "Cookie": f"session={secret}",
                "Proxy-Authorization": f"Bearer {secret}",
                "X-Api-Key": secret,
            },
        )
        restored = None
        try:
            serialized = client.to_json()
            self.assertNotIn(secret, serialized)
            self.assertNotIn("private-codex-home", serialized)
            self.assertNotIn("credential", serialized.lower())
            self.assertNotIn("authorization", serialized.lower())
            self.assertNotIn("cookie", serialized.lower())
            self.assertNotIn("proxy-authorization", serialized.lower())
            self.assertNotIn("x-api-key", serialized.lower())

            restored = CodexSubscriptionChatClient.from_json(serialized)
            self.assertEqual(restored.model, "json-model")
            self.assertEqual(restored._default_headers, {"X-Safe": "kept"})
            self.assertEqual(
                client._openai_client.default_headers["X-Safe"],
                "kept",
            )
            self.assertNotEqual(
                client._openai_client.default_headers.get("Authorization"),
                f"Bearer {secret}",
            )
        finally:
            await client.aclose()
            if restored is not None:
                await restored.aclose()

    async def test_from_dict_injects_credential_dependency(self) -> None:
        credential = CodexOAuthCredential(codex_home=Path("/tmp/injected-home"))
        restored = CodexSubscriptionChatClient.from_dict(
            {
                "type": "codex_subscription_chat_client",
                "model": "injected-model",
                "base_url": "https://example.test/codex/",
            },
            dependencies={
                "codex_subscription_chat_client": {
                    "credential": credential,
                },
            },
        )
        try:
            self.assertIs(restored.credential, credential)
        finally:
            await restored.aclose()

    async def test_from_dict_drops_serialized_authentication_headers(self) -> None:
        secret = "serialized-secret"
        restored = CodexSubscriptionChatClient.from_dict({
            "type": "codex_subscription_chat_client",
            "model": "safe-model",
            "default_headers": {
                "X-Safe": "kept",
                "Authorization": f"Bearer {secret}",
                "Cookie": f"session={secret}",
            },
        })
        try:
            self.assertEqual(restored._default_headers, {"X-Safe": "kept"})
            self.assertNotIn(secret, repr(restored._openai_client.default_headers))
        finally:
            await restored.aclose()

if __name__ == "__main__":
    unittest.main()
