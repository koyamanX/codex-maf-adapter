import asyncio
import base64
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from codex_maf_adapter.codex_oauth import (
    CodexOAuthCredential,
    CodexOAuthError,
    _TransientAuthReadError,
)


def jwt(payload: dict[str, object]) -> str:
    raw = json.dumps(payload).encode("utf-8")
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"header.{encoded}.signature"


class CodexOAuthCredentialTests(unittest.IsolatedAsyncioTestCase):
    async def test_reads_access_token_and_account_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            access = jwt({
                "exp": int((datetime.now(timezone.utc) + timedelta(hours=1)).timestamp()),
                "chatgpt_account_id": "account-123",
            })
            auth_path = home / "auth.json"
            auth_path.write_text(
                json.dumps({
                    "auth_mode": "chatgpt",
                    "tokens": {
                        "access_token": access,
                        "id_token": access,
                        "refresh_token": "not-used",
                    },
                }),
                encoding="utf-8",
            )
            os.chmod(auth_path, 0o600)

            credential = CodexOAuthCredential(
                codex_home=home,
                refresh_callback=self._unexpected_refresh,
            )

            self.assertEqual(await credential.get_access_token(), access)
            self.assertEqual(await credential.get_account_id(), "account-123")

    async def test_refreshes_expiring_token(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            auth_path = home / "auth.json"
            expired = jwt({
                "exp": int((datetime.now(timezone.utc) - timedelta(minutes=1)).timestamp()),
                "chatgpt_account_id": "account-123",
            })
            refreshed = jwt({
                "exp": int((datetime.now(timezone.utc) + timedelta(hours=1)).timestamp()),
                "chatgpt_account_id": "account-123",
            })

            def write(token: str) -> None:
                auth_path.write_text(
                    json.dumps({
                        "auth_mode": "chatgpt",
                        "tokens": {
                            "access_token": token,
                            "id_token": token,
                            "refresh_token": "not-used",
                        },
                    }),
                    encoding="utf-8",
                )
                os.chmod(auth_path, 0o600)

            write(expired)
            refresh_count = 0

            async def refresh() -> None:
                nonlocal refresh_count
                refresh_count += 1
                write(refreshed)

            credential = CodexOAuthCredential(
                codex_home=home,
                refresh_callback=refresh,
            )

            self.assertEqual(await credential.get_access_token(), refreshed)
            self.assertEqual(refresh_count, 1)

    async def test_concurrent_rejections_refresh_the_same_token_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            auth_path = home / "auth.json"
            rejected = jwt({"chatgpt_account_id": "account-old"})
            refreshed = jwt({"chatgpt_account_id": "account-new"})

            def write(token: str) -> None:
                auth_path.write_text(
                    json.dumps({
                        "auth_mode": "chatgpt",
                        "tokens": {"access_token": token},
                    }),
                    encoding="utf-8",
                )
                os.chmod(auth_path, 0o600)

            write(rejected)
            refresh_count = 0

            async def refresh() -> None:
                nonlocal refresh_count
                refresh_count += 1
                await asyncio.sleep(0)
                write(refreshed)

            credential = CodexOAuthCredential(
                codex_home=home,
                refresh_callback=refresh,
            )
            results = await asyncio.gather(*(
                credential.refresh_after_rejection(rejected)
                for _ in range(5)
            ))

            self.assertEqual(refresh_count, 1)
            self.assertEqual(results.count(True), 1)
            self.assertEqual(results.count(False), 4)

    async def test_retries_transient_partial_auth_file(self) -> None:
        credential = CodexOAuthCredential(
            codex_home="/unused",
            auth_read_attempts=3,
            auth_read_delay_seconds=0,
            refresh_callback=self._unexpected_refresh,
        )
        valid = {
            "auth_mode": "chatgpt",
            "tokens": {"access_token": jwt({"exp": 4102444800})},
        }
        with mock.patch.object(
            credential,
            "_load_auth_once",
            side_effect=[_TransientAuthReadError(), valid],
        ) as load:
            self.assertEqual(await credential.get_access_token(), valid["tokens"]["access_token"])
            self.assertEqual(load.call_count, 2)

    async def test_transient_auth_retry_is_bounded(self) -> None:
        credential = CodexOAuthCredential(
            codex_home="/unused",
            auth_read_attempts=3,
            auth_read_delay_seconds=0,
            refresh_callback=self._unexpected_refresh,
        )
        with mock.patch.object(
            credential,
            "_load_auth_once",
            side_effect=_TransientAuthReadError(),
        ) as load:
            with self.assertRaisesRegex(CodexOAuthError, "after 3 attempts"):
                await credential.get_access_token()
            self.assertEqual(load.call_count, 3)

    @unittest.skipUnless(os.name == "posix", "POSIX flock test")
    async def test_two_credentials_refresh_rejected_token_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            auth_path = home / "auth.json"
            rejected = jwt({"chatgpt_account_id": "account-old"})
            refreshed = jwt({"chatgpt_account_id": "account-new"})

            def write(token: str) -> None:
                auth_path.write_text(json.dumps({
                    "auth_mode": "chatgpt",
                    "tokens": {"access_token": token},
                }), encoding="utf-8")
                os.chmod(auth_path, 0o600)

            write(rejected)
            refresh_count = 0

            async def refresh() -> None:
                nonlocal refresh_count
                refresh_count += 1
                await asyncio.sleep(0.02)
                write(refreshed)

            credentials = [
                CodexOAuthCredential(codex_home=home, refresh_callback=refresh)
                for _ in range(2)
            ]
            results = await asyncio.gather(*(
                credential.refresh_after_rejection(rejected)
                for credential in credentials
            ))
            self.assertEqual(refresh_count, 1)
            self.assertEqual(results.count(True), 1)
            self.assertEqual(results.count(False), 1)

    async def test_ambiguous_organizations_do_not_select_first_account(self) -> None:
        claims = {
            "organizations": [{"id": "wrong-first"}, {"id": "possibly-right"}],
        }
        self.assertIsNone(CodexOAuthCredential._account_id_from_claims(claims))

    async def test_non_posix_does_not_apply_posix_mode_check(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            auth_path = home / "auth.json"
            auth_path.write_text(json.dumps({
                "auth_mode": "chatgpt",
                "tokens": {"access_token": jwt({"exp": 4102444800})},
            }), encoding="utf-8")
            os.chmod(auth_path, 0o666)
            credential = CodexOAuthCredential(
                codex_home=home,
                refresh_callback=self._unexpected_refresh,
            )
            with mock.patch("codex_maf_adapter.codex_oauth.os.name", "nt"):
                self.assertIsInstance(credential._load_auth(), dict)

    async def _unexpected_refresh(self) -> None:
        self.fail("refresh should not have been called")


if __name__ == "__main__":
    unittest.main()
