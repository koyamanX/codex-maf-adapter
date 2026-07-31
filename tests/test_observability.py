import logging
import unittest

import httpx

from codex_maf_adapter import CodexSubscriptionChatClient
from codex_maf_adapter.chat_client import _CodexOAuthRetryAuth


class _SecretCredential:
    token = "secret-bearer-token"
    account_id = "secret-account-id"

    async def get_access_token(self) -> str:
        return self.token

    async def get_account_id(self) -> str:
        return self.account_id

    async def refresh_after_rejection(self, rejected_access_token: str) -> bool:
        self.token = "secret-refreshed-token"
        self.account_id = "secret-refreshed-account"
        return True


class ObservabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_auth_retry_logs_structured_safe_metadata_only(self) -> None:
        credential = _SecretCredential()
        statuses = iter((401, 200))

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(next(statuses))

        with self.assertLogs("codex_maf_adapter.chat_client", "INFO") as captured:
            async with httpx.AsyncClient(
                auth=_CodexOAuthRetryAuth(credential),  # type: ignore[arg-type]
                transport=httpx.MockTransport(handler),
            ) as client:
                response = await client.post(
                    "https://example.test/responses",
                    headers={"Cookie": "session=secret-cookie"},
                    content=b"secret-prompt-body",
                )

        self.assertEqual(response.status_code, 200)
        retry = next(
            record for record in captured.records
            if getattr(record, "event", None) == "codex.auth.retry"
        )
        self.assertEqual(retry.http_status, 401)
        self.assertEqual(retry.failure_category, "authentication")
        self.assertEqual(retry.retry_attempt, 1)
        output = "\n".join(captured.output)
        for secret in (
            "secret-bearer-token",
            "secret-refreshed-token",
            "secret-account-id",
            "secret-refreshed-account",
            "secret-cookie",
            "secret-prompt-body",
        ):
            self.assertNotIn(secret, output)

    async def test_request_failure_is_classified_without_request_data(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, content=b"secret-response-body")

        credential = _SecretCredential()
        client = CodexSubscriptionChatClient(
            model="safe-model",
            base_url="https://example.test/codex",
            credential=credential,  # type: ignore[arg-type]
            http_transport=httpx.MockTransport(handler),
            max_retries=0,
        )
        try:
            with self.assertLogs(
                "codex_maf_adapter.chat_client", "WARNING"
            ) as captured:
                response = await client._http_client.post(
                    "https://example.test/private?key=secret-query",
                    content=b"secret-request-body",
                )
            self.assertEqual(response.status_code, 429)
            record = captured.records[0]
            self.assertEqual(record.event, "codex.request.failed")
            self.assertEqual(record.http_status, 429)
            self.assertEqual(record.failure_category, "rate_limit")
            output = "\n".join(captured.output)
            self.assertNotIn("secret-query", output)
            self.assertNotIn("secret-request-body", output)
            self.assertNotIn("secret-response-body", output)
        finally:
            await client.aclose()

    async def test_telemetry_identity_and_serialization_are_safe(self) -> None:
        credential = _SecretCredential()
        client = CodexSubscriptionChatClient(
            model="telemetry-model",
            base_url="https://example.test/codex/",
            credential=credential,  # type: ignore[arg-type]
            default_headers={
                "Authorization": "Bearer serialized-secret",
                "Cookie": "session=serialized-cookie",
            },
        )
        try:
            self.assertEqual(
                client.otel_provider_name,
                "openai.codex_subscription",
            )
            self.assertEqual(client.model, "telemetry-model")
            self.assertEqual(client.service_url(), "https://example.test/codex")
            serialized = client.to_json()
            self.assertNotIn("serialized-secret", serialized)
            self.assertNotIn("serialized-cookie", serialized)
            self.assertNotIn(credential.token, serialized)
            self.assertNotIn(credential.account_id, serialized)
        finally:
            await client.aclose()

    async def test_lifecycle_log_contains_model_but_no_credentials(self) -> None:
        credential = _SecretCredential()
        client = CodexSubscriptionChatClient(
            model="lifecycle-model",
            credential=credential,  # type: ignore[arg-type]
        )
        with self.assertLogs(
            "codex_maf_adapter.chat_client", "DEBUG"
        ) as captured:
            await client.aclose()
        record = next(
            record for record in captured.records
            if getattr(record, "event", None) == "codex.client.closing"
        )
        self.assertEqual(record.model, "lifecycle-model")
        output = "\n".join(captured.output)
        self.assertNotIn(credential.token, output)
        self.assertNotIn(credential.account_id, output)
