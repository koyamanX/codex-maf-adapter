from __future__ import annotations

import asyncio
import base64
import json
import os
import stat
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class _TransientAuthReadError(OSError):
    pass


class CodexOAuthError(RuntimeError):
    """Raised when Codex ChatGPT OAuth credentials cannot be used."""


RefreshCallback = Callable[[], Awaitable[None]]


class CodexOAuthCredential:
    """Read and refresh OAuth credentials managed by Codex."""

    def __init__(
        self,
        *,
        codex_home: str | Path | None = None,
        refresh_skew_seconds: int = 300,
        refresh_callback: RefreshCallback | None = None,
        auth_read_attempts: int = 4,
        auth_read_delay_seconds: float = 0.025,
        refresh_lock_timeout_seconds: float = 5.0,
    ) -> None:
        if refresh_skew_seconds < 0:
            raise ValueError("refresh_skew_seconds must be non-negative")
        if auth_read_attempts < 1:
            raise ValueError("auth_read_attempts must be at least 1")
        if auth_read_delay_seconds < 0:
            raise ValueError("auth_read_delay_seconds must be non-negative")
        if refresh_lock_timeout_seconds < 0:
            raise ValueError("refresh_lock_timeout_seconds must be non-negative")

        configured_home = codex_home or os.environ.get("CODEX_HOME")
        self.codex_home = (
            Path(configured_home or Path.home() / ".codex")
            .expanduser()
            .resolve()
        )
        self.auth_path = self.codex_home / "auth.json"
        self.refresh_skew_seconds = refresh_skew_seconds
        self.auth_read_attempts = auth_read_attempts
        self.auth_read_delay_seconds = auth_read_delay_seconds
        self.refresh_lock_timeout_seconds = refresh_lock_timeout_seconds
        self._refresh_callback = refresh_callback or self._refresh_with_codex_sdk
        self._refresh_lock = asyncio.Lock()

    async def get_access_token(self) -> str:
        """Return a non-expired ChatGPT OAuth access token."""
        async with self._refresh_lock:
            token = await self._load_access_token()

            if self._expires_soon(token):
                async with self._interprocess_refresh_lock():
                    token = await self._load_access_token()
                    if self._expires_soon(token):
                        await self._refresh_callback()
                        token = await self._load_access_token()

                if self._expires_soon(token):
                    raise CodexOAuthError(
                        "Codex OAuth access token is still expired after refresh. "
                        "Run Codex login again."
                    )

            return token

    async def get_account_id(self) -> str:
        """Return the ChatGPT account ID required by the Codex backend."""
        await self.get_access_token()
        account_id = self._extract_account_id(await self._load_auth_async())
        if not account_id:
            raise CodexOAuthError(
                "Could not determine ChatGPT account ID from Codex auth.json. "
                "Run Codex login again."
            )
        return account_id

    async def refresh_after_rejection(self, rejected_access_token: str) -> bool:
        """Refresh if the rejected token is still current."""
        async with self._refresh_lock:
            async with self._interprocess_refresh_lock():
                current_token = await self._load_access_token()
                if current_token != rejected_access_token:
                    return False

                await self._refresh_callback()
                refreshed_token = await self._load_access_token()
                if refreshed_token == rejected_access_token:
                    raise CodexOAuthError(
                        "Codex OAuth refresh did not replace the rejected access token. "
                        "Run Codex login again."
                    )
                return True

    async def _refresh_with_codex_sdk(self) -> None:
        from openai_codex import AsyncCodex

        async with AsyncCodex() as codex:
            account = await codex.account(refresh_token=True)
            if account.account is None:
                raise CodexOAuthError(
                    "No authenticated Codex account. Run the device-code or browser login first."
                )

    def _load_auth(self) -> dict[str, Any]:
        try:
            return self._load_auth_once()
        except _TransientAuthReadError as exc:
            raise CodexOAuthError(f"Failed to read Codex auth file: {self.auth_path}") from exc

    async def _load_auth_async(self) -> dict[str, Any]:
        last_error: _TransientAuthReadError | None = None
        for attempt in range(self.auth_read_attempts):
            try:
                return self._load_auth_once()
            except _TransientAuthReadError as exc:
                last_error = exc
                if attempt + 1 < self.auth_read_attempts:
                    await asyncio.sleep(self.auth_read_delay_seconds)
        raise CodexOAuthError(
            f"Failed to read Codex auth file after "
            f"{self.auth_read_attempts} attempts: {self.auth_path}"
        ) from last_error

    async def _load_access_token(self) -> str:
        return self._extract_access_token(await self._load_auth_async())

    def _load_auth_once(self) -> dict[str, Any]:
        try:
            file_stat = self.auth_path.stat()
        except FileNotFoundError as exc:
            raise _TransientAuthReadError from exc

        if os.name == "posix" and file_stat.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise CodexOAuthError(
                f"Codex auth file permissions are too broad: {self.auth_path}. "
                f"Run: chmod 600 {self.auth_path}"
            )

        try:
            value = json.loads(self.auth_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise _TransientAuthReadError from exc

        if not isinstance(value, dict):
            raise CodexOAuthError("Codex auth file must contain a JSON object")
        if value.get("auth_mode") != "chatgpt":
            raise CodexOAuthError(
                "Codex is not authenticated with ChatGPT OAuth. "
                "Log in with ChatGPT rather than an API key."
            )
        return value

    @asynccontextmanager
    async def _interprocess_refresh_lock(self):
        """Serialize token refresh across processes on POSIX."""
        if os.name != "posix":
            yield
            return

        import fcntl

        self.codex_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_path = self.codex_home / ".maf-oauth-refresh.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.refresh_lock_timeout_seconds
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    if loop.time() >= deadline:
                        raise CodexOAuthError(
                            "Timed out waiting for another process to refresh Codex OAuth state"
                        ) from exc
                    await asyncio.sleep(min(0.01, max(0.0, deadline - loop.time())))
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    @staticmethod
    def _extract_access_token(auth: dict[str, Any]) -> str:
        tokens = auth.get("tokens")
        if not isinstance(tokens, dict):
            raise CodexOAuthError("Codex auth file does not contain OAuth tokens")
        token = tokens.get("access_token")
        if not isinstance(token, str) or not token:
            raise CodexOAuthError("Codex auth file does not contain an access token")
        return token

    @classmethod
    def _extract_account_id(cls, auth: dict[str, Any]) -> str | None:
        tokens = auth.get("tokens")
        if isinstance(tokens, dict):
            direct = tokens.get("account_id")
            if isinstance(direct, str) and direct:
                return direct

            for key in ("id_token", "access_token"):
                token = tokens.get(key)
                if isinstance(token, str):
                    claims = cls._decode_jwt_payload(token)
                    account_id = cls._account_id_from_claims(claims)
                    if account_id:
                        return account_id

        top_level = auth.get("account_id")
        return top_level if isinstance(top_level, str) and top_level else None

    @staticmethod
    def _account_id_from_claims(claims: dict[str, Any]) -> str | None:
        direct = claims.get("chatgpt_account_id")
        if isinstance(direct, str) and direct:
            return direct

        nested = claims.get("https://api.openai.com/auth")
        if isinstance(nested, dict):
            value = nested.get("chatgpt_account_id")
            if isinstance(value, str) and value:
                return value

        organizations = claims.get("organizations")
        if isinstance(organizations, list) and len(organizations) == 1:
            only = organizations[0]
            if isinstance(only, dict):
                value = only.get("id")
                if isinstance(value, str) and value:
                    return value
        return None

    def _expires_soon(self, token: str) -> bool:
        claims = self._decode_jwt_payload(token)
        expires_at = claims.get("exp")
        if not isinstance(expires_at, int | float):
            return False
        now = datetime.now(timezone.utc).timestamp()
        return expires_at <= now + self.refresh_skew_seconds

    @staticmethod
    def _decode_jwt_payload(token: str) -> dict[str, Any]:
        parts = token.split(".")
        if len(parts) != 3:
            return {}
        try:
            payload = parts[1]
            payload += "=" * (-len(payload) % 4)
            decoded = base64.urlsafe_b64decode(payload.encode("ascii"))
            value = json.loads(decoded)
            return value if isinstance(value, dict) else {}
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
            return {}
