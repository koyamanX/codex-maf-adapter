#!/usr/bin/env python3
"""Guarded live smoke probe for Codex subscription structured output.

Network traffic is possible only when both ``--live`` and
``CODEX_LIVE_TEST=1`` are supplied. Output intentionally excludes prompts,
response text, parsed values, request bodies, and authentication material.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
from collections.abc import Sequence
from typing import Any

from agent_framework import Message
from pydantic import BaseModel, ConfigDict

from codex_maf_adapter import CodexSubscriptionChatClient


CASES = ("mapping", "pydantic", "stream", "two-turn")


class SmokeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    count: int


def _usage(response: Any) -> dict[str, int | float]:
    usage = getattr(response, "usage_details", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        raw = usage.model_dump(exclude_none=True)
    elif hasattr(usage, "to_dict"):
        raw = usage.to_dict()
    elif isinstance(usage, dict):
        raw = usage
    else:
        return {}
    return {
        str(key): value
        for key, value in raw.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _summary(
    case: str,
    response: Any,
    *,
    parsed: Any = None,
    schema_valid: bool,
    updates: int | None = None,
) -> dict[str, Any]:
    finish = getattr(response, "finish_reason", None)
    result: dict[str, Any] = {
        "case": case,
        "parsed_type": type(parsed).__name__ if parsed is not None else None,
        "schema_valid": schema_valid,
        "finish_status": getattr(finish, "value", finish),
        "model": getattr(response, "model", None),
        "usage": _usage(response),
    }
    if updates is not None:
        result["updates"] = updates
    return result


async def _mapping(client: CodexSubscriptionChatClient) -> dict[str, Any]:
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "smoke_result",
            "strict": True,
            "schema": SmokeResult.model_json_schema(),
        },
    }
    response = await client.get_response(
        [Message("user", ["Return a label and the integer 2."])],
        options={"response_format": schema},
    )
    parsed = SmokeResult.model_validate_json(response.text)
    return _summary("mapping", response, parsed=parsed, schema_valid=True)


async def _pydantic(client: CodexSubscriptionChatClient) -> dict[str, Any]:
    response = await client.get_response(
        [Message("user", ["Return a short label and the integer 3."])],
        options={"response_format": SmokeResult},
    )
    parsed = response.value
    return _summary(
        "pydantic",
        response,
        parsed=parsed,
        schema_valid=isinstance(parsed, SmokeResult),
    )


async def _stream(client: CodexSubscriptionChatClient) -> dict[str, Any]:
    stream = client.get_response(
        [Message("user", ["Return a short label and the integer 4."])],
        stream=True,
        options={"response_format": SmokeResult},
    )
    updates = 0
    async for _ in stream:
        updates += 1
    response = await stream.get_final_response()
    parsed = response.value
    return _summary(
        "stream",
        response,
        parsed=parsed,
        schema_valid=isinstance(parsed, SmokeResult),
        updates=updates,
    )


async def _two_turn(client: CodexSubscriptionChatClient) -> dict[str, Any]:
    # The nonce is non-secret and is deliberately never printed.
    nonce = secrets.token_hex(4)
    first = await client.get_response(
        [Message("user", [f"Remember nonce {nonce}. Reply briefly."])],
        options={"reasoning": {"effort": "low"}},
    )
    replay: list[Message] = [
        Message("user", [f"Remember nonce {nonce}. Reply briefly."]),
        *first.messages,
        Message("user", ["State whether you remember the nonce. Reply briefly."]),
    ]
    second = await client.get_response(
        replay,
        options={"reasoning": {"effort": "low"}},
    )
    usage = _usage(first)
    for key, value in _usage(second).items():
        usage[key] = usage.get(key, 0) + value
    result = _summary(
        "two-turn",
        second,
        schema_valid=bool(second.messages),
    )
    result["usage"] = usage
    result["turns"] = 2
    return result


async def _run(model: str, cases: Sequence[str]) -> None:
    handlers = {
        "mapping": _mapping,
        "pydantic": _pydantic,
        "stream": _stream,
        "two-turn": _two_turn,
    }
    async with CodexSubscriptionChatClient(model=model) as client:
        for case in cases:
            try:
                result = await handlers[case](client)
                result["ok"] = bool(result["schema_valid"])
            except Exception as exc:
                result = {
                    "case": case,
                    "ok": False,
                    "error_type": type(exc).__name__,
                }
            print(json.dumps(result, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--case",
        action="append",
        choices=CASES,
        dest="cases",
        help="Case to run; repeat to select multiple (default: all).",
    )
    args = parser.parse_args()
    cases = args.cases or list(CASES)
    model = os.environ.get("CODEX_SUBSCRIPTION_MODEL", "")

    if not args.live:
        print(json.dumps({"live": False, "cases": cases, "model_set": bool(model)}))
        return 0
    if os.environ.get("CODEX_LIVE_TEST") != "1":
        parser.error("--live requires CODEX_LIVE_TEST=1")
    if not model:
        parser.error(
            "--live requires the CODEX_SUBSCRIPTION_MODEL environment variable"
        )

    asyncio.run(_run(model, cases))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
