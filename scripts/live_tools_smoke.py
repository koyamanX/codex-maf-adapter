#!/usr/bin/env python3
"""Guarded live-backend probes for MAF function calling."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Awaitable, Mapping, Sequence
from typing import Any

from agent_framework import Agent, ChatResponse, ChatResponseUpdate, Message, ResponseStream, tool

from codex_maf_adapter import CodexSubscriptionChatClient


CASES = ("single", "parallel", "failure")


class CountingChatClient(CodexSubscriptionChatClient):
    """Count provider requests without inspecting or logging their contents."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.request_count = 0

    def _inner_get_response(
        self,
        *,
        messages: Sequence[Message],
        options: Mapping[str, Any],
        stream: bool = False,
        **kwargs: Any,
    ) -> (
        Awaitable[ChatResponse]
        | ResponseStream[ChatResponseUpdate, ChatResponse]
    ):
        self.request_count += 1
        return super()._inner_get_response(
            messages=messages,
            options=options,
            stream=stream,
            **kwargs,
        )


def _emit(case: str, status: str, **counts: int | bool) -> None:
    # Deliberately exclude prompts, model output, tool results, and credentials.
    print(json.dumps(
        {"event": "live_tools_smoke", "case": case, "status": status, **counts},
        sort_keys=True,
    ))


def _client(model: str, *, max_calls: int) -> CountingChatClient:
    return CountingChatClient(
        model=model,
        function_invocation_configuration={
            "enabled": True,
            "max_iterations": 3,
            "max_function_calls": max_calls,
            "max_consecutive_errors_per_request": 1,
            "terminate_on_unknown_calls": True,
            "include_detailed_errors": False,
        },
    )


async def _single(model: str) -> None:
    arguments: list[int] = []

    @tool(max_invocations=1)
    async def increment(value: int) -> int:
        """Increment an integer by one."""
        arguments.append(value)
        return value + 1

    client = _client(model, max_calls=1)
    agent = Agent(
        client=client,
        tools=[increment],
        instructions="Call increment exactly once, then give a brief final answer.",
        default_options={"store": False},
    )
    try:
        response = await asyncio.wait_for(
            agent.run("Use increment on the integer 7."),
            timeout=120,
        )
        _emit(
            "single",
            "ok",
            request_count=client.request_count,
            tool_call_count=len(arguments),
            arguments_valid=arguments == [7],
            final_response_present=bool(response.messages),
        )
    finally:
        await client.aclose()


async def _parallel(model: str) -> None:
    arguments: list[int] = []

    @tool(max_invocations=2)
    async def square(value: int) -> int:
        """Return the square of an integer."""
        arguments.append(value)
        return value * value

    client = _client(model, max_calls=2)
    agent = Agent(
        client=client,
        tools=[square],
        instructions=(
            "Call square twice in one parallel tool-call turn for the two "
            "requested integers, then give a brief final answer."
        ),
        default_options={
            "store": False,
            "allow_multiple_tool_calls": True,
            "parallel_tool_calls": True,
        },
    )
    try:
        response = await asyncio.wait_for(
            agent.run("Square the integers 3 and 4 using two parallel calls."),
            timeout=120,
        )
        _emit(
            "parallel",
            "ok",
            request_count=client.request_count,
            tool_call_count=len(arguments),
            arguments_valid=sorted(arguments) == [3, 4],
            final_response_present=bool(response.messages),
        )
    finally:
        await client.aclose()


async def _failure(model: str) -> None:
    attempts = 0

    @tool(max_invocations=1, max_invocation_exceptions=1)
    async def fail_once() -> str:
        """Raise one intentional test exception."""
        nonlocal attempts
        attempts += 1
        raise RuntimeError("intentional live smoke failure")

    client = _client(model, max_calls=1)
    agent = Agent(
        client=client,
        tools=[fail_once],
        instructions=(
            "Call fail_once exactly once. If it fails, do not retry it; "
            "give a brief final answer acknowledging failure."
        ),
        default_options={"store": False},
    )
    try:
        response = await asyncio.wait_for(
            agent.run("Run the failure-handling probe."),
            timeout=120,
        )
        _emit(
            "failure",
            "ok",
            request_count=client.request_count,
            tool_call_count=attempts,
            arguments_valid=attempts == 1,
            final_response_present=bool(response.messages),
        )
    finally:
        await client.aclose()


async def run_live(model: str, cases: list[str]) -> None:
    runners = {
        "single": _single,
        "parallel": _parallel,
        "failure": _failure,
    }
    for case in cases:
        try:
            await runners[case](model)
        except Exception:
            _emit(case, "error", final_response_present=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run guarded live function-calling probes."
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--case",
        action="append",
        choices=CASES,
        dest="cases",
        help="case to run; repeat to select multiple (default: all)",
    )
    args = parser.parse_args()

    model = os.environ.get("CODEX_SUBSCRIPTION_MODEL", "").strip()
    if not model:
        parser.error("CODEX_SUBSCRIPTION_MODEL must name an available model")

    cases = list(dict.fromkeys(args.cases or CASES))
    live_enabled = args.live and os.environ.get("CODEX_LIVE_TEST") == "1"
    if args.dry_run:
        print(json.dumps({
            "event": "live_tools_smoke_configuration",
            "status": "valid",
            "live_enabled": live_enabled,
            "case_count": len(cases),
        }, sort_keys=True))
        return 0
    if not live_enabled:
        parser.error(
            "live requests require --live and CODEX_LIVE_TEST=1"
        )

    asyncio.run(run_live(model, cases))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
