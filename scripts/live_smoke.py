#!/usr/bin/env python3
"""Opt-in smoke test against the live ChatGPT Codex backend."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Mapping
from typing import Any

from agent_framework import Agent

from codex_maf_adapter import CodexSubscriptionChatClient


def enabled_by_environment() -> bool:
    return os.environ.get("CODEX_LIVE_TEST") == "1"


def safe_usage(value: Any) -> dict[str, int | float]:
    """Return only known aggregate counters; never serialize an arbitrary object."""
    if not isinstance(value, Mapping):
        return {}
    allowed = {
        "input_token_count",
        "output_token_count",
        "total_token_count",
        "input_tokens",
        "output_tokens",
        "total_tokens",
    }
    return {
        str(key): count
        for key, count in value.items()
        if key in allowed
        and isinstance(count, int | float)
        and not isinstance(count, bool)
    }


def report(label: str, response: Any, model: str, print_response: bool) -> None:
    event = {
        "event": "live_smoke_response",
        "step": label,
        "status": "ok",
        "model": model,
        "usage": safe_usage(getattr(response, "usage_details", None)),
    }
    print(json.dumps(event, sort_keys=True))
    if print_response:
        # This is deliberately opt-in because model output can repeat prompt or
        # other context. CI never enables it.
        print(getattr(response, "text", ""))


async def run_live(model: str, print_response: bool) -> None:
    client = CodexSubscriptionChatClient(model=model)
    agent = Agent(
        client=client,
        id="codex-subscription-live-smoke",
        name="CodexSubscriptionLiveSmoke",
        instructions="Answer briefly. Do not use tools.",
        default_options={
            "store": False,
            "include": ["reasoning.encrypted_content"],
        },
    )

    async with agent:
        standalone = await agent.run("Reply with the single word OK.")
        report("single_text", standalone, model, print_response)

        session = agent.create_session(session_id="live-smoke-stateless-history")
        first = await agent.run(
            "Remember the nonce blue-orchid. Reply with OK.",
            session=session,
        )
        report("stateless_turn_1", first, model, print_response)
        second = await agent.run(
            "Reply with only the nonce from the previous turn.",
            session=session,
        )
        report("stateless_turn_2", second, model, print_response)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a guarded live smoke test against the Codex backend."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="explicitly allow live requests (alternative: CODEX_LIVE_TEST=1)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate configuration without reading credentials or using network",
    )
    parser.add_argument(
        "--print-response",
        action="store_true",
        help="print model text; unsafe for shared CI logs and disabled by default",
    )
    args = parser.parse_args()

    model = os.environ.get("CODEX_SUBSCRIPTION_MODEL", "").strip()
    if not model:
        parser.error("CODEX_SUBSCRIPTION_MODEL must name an available model")

    opted_in = args.live or enabled_by_environment()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "event": "live_smoke_configuration",
                    "status": "valid",
                    "model": model,
                    "live_enabled": opted_in,
                    "would_print_response": args.print_response,
                },
                sort_keys=True,
            )
        )
        return 0

    if not opted_in:
        parser.error(
            "live requests are disabled; pass --live or set CODEX_LIVE_TEST=1"
        )

    asyncio.run(run_live(model, args.print_response))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
