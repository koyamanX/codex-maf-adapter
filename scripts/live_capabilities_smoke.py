#!/usr/bin/env python3
"""Guarded live probes for the experimental Codex subscription backend.

Without both ``--live`` and ``CODEX_LIVE_TEST=1`` this script performs no
network or credential access and prints only the planned cases.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
from collections.abc import Awaitable, Callable
from typing import Any

from agent_framework import Content, Message

from codex_maf_adapter import (
    CodexInvalidOptionError,
    CodexModelUnavailableError,
    CodexSubscriptionChatClient,
)

LIVE_CASES = (
    "tiny_png_input",
    "minimal_pdf_input",
    "missing_model_404",
    "invalid_option_400",
    "web_search_provider_tool",
    "web_search_current_provider_tool",
    "image_generation",
    "code_interpreter",
    "shell",
    "file_search",
    "mcp",
)
PROVIDER_TOOL_TYPES = (
    "web_search_preview",
    "web_search",
    "image_generation",
    "code_interpreter",
    "shell",
    "file_search",
    "mcp",
)
LIVE_TIMEOUT_SECONDS = 120


TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAEAAAABAAQAAAACCEkxzAAAAIGNIUk0AAHomAACAhAAA+gAA"
    "AIDoAAB1MAAA6mAAADqYAAAXcJy6UTwAAAACYktHRAAB3YoTpAAAAAd0SU1FB+oHHwEqLnMu"
    "ok0AAAAldEVYdGRhdGU6Y3JlYXRlADIwMjYtMDctMzFUMDE6NDI6NDYrMDA6MDBHgTzWAAAA"
    "JXRFWHRkYXRlOm1vZGlmeQAyMDI2LTA3LTMxVDAxOjQyOjQ2KzAwOjAwNtyEagAAACh0RVh0"
    "ZGF0ZTp0aW1lc3RhbXAAMjAyNi0wNy0zMVQwMTo0Mjo0NiswMDowMGHJpbUAAAASSURBVCjP"
    "Y/gPBQyjjFEG6QwA49P+EHULNWoAAAAASUVORK5CYII="
)


def _minimal_pdf() -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        b"<< /Length 35 >>\nstream\nBT /F1 12 Tf 20 100 Td (probe) Tj ET\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    result = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, body in enumerate(objects, 1):
        offsets.append(len(result))
        result.extend(f"{index} 0 obj\n".encode())
        result.extend(body)
        result.extend(b"\nendobj\n")
    xref = len(result)
    result.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    result.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        result.extend(f"{offset:010d} 00000 n \n".encode())
    result.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n"
        ).encode()
    )
    return bytes(result)


MINIMAL_PDF = _minimal_pdf()


def emit(case: str, result: str, *, category: str | None = None) -> None:
    payload = {"case": case, "result": result}
    if category:
        payload["category"] = category
    print(json.dumps(payload, sort_keys=True))


async def run_case(
    name: str,
    operation: Callable[[], Awaitable[Any]],
    expected_error: type[Exception] | None = None,
) -> None:
    try:
        async with asyncio.timeout(LIVE_TIMEOUT_SECONDS):
            await operation()
    except Exception as exc:
        if expected_error and isinstance(exc, expected_error):
            emit(name, "expected_error", category=type(exc).__name__)
        else:
            emit(
                name,
                "error",
                category=f"{type(exc).__module__}.{type(exc).__name__}",
            )
    else:
        if expected_error:
            emit(name, "error", category="expected_error_not_raised")
        else:
            emit(name, "success")


async def require_content_types(
    operation: Awaitable[Any],
    required: set[str],
) -> Any:
    response = await operation
    observed = {
        content.type
        for message in response.messages
        for content in message.contents
    }
    if not required <= observed:
        raise RuntimeError("required provider tool content was not returned")
    return response


async def live(model: str, cases: set[str]) -> None:
    client = CodexSubscriptionChatClient(
        model=model,
        experimental_provider_tools=PROVIDER_TOOL_TYPES,
    )
    missing_model = CodexSubscriptionChatClient(
        model="codex-maf-intentionally-missing-model",
    )
    try:
        if "tiny_png_input" in cases:
            await run_case(
                "tiny_png_input",
                lambda: client.get_response([
                    Message("user", [Content.from_data(TINY_PNG, "image/png")])
                ]),
            )
        if "minimal_pdf_input" in cases:
            await run_case(
                "minimal_pdf_input",
                lambda: client.get_response([
                    Message(
                        "user",
                        [Content.from_data(MINIMAL_PDF, "application/pdf")],
                    )
                ]),
            )
        if "missing_model_404" in cases:
            await run_case(
                "missing_model_404",
                lambda: missing_model.get_response([Message("user", ["ping"])]),
                CodexModelUnavailableError,
            )
        if "invalid_option_400" in cases:
            await run_case(
                "invalid_option_400",
                lambda: client.get_response(
                    [Message("user", ["ping"])],
                    options={"temperature": 999.0},
                ),
                CodexInvalidOptionError,
            )
        if "web_search_provider_tool" in cases:
            await run_case(
                "web_search_provider_tool",
                lambda: client.get_response(
                    [Message("user", ["Find the official Python website."])],
                    options={
                        "tools": [{
                            "type": "web_search_preview",
                            "search_context_size": "low",
                        }]
                    },
                ),
            )
        if "web_search_current_provider_tool" in cases:
            await run_case(
                "web_search_current_provider_tool",
                lambda: require_content_types(
                    client.get_response(
                        [Message("user", ["Find the official Python website."])],
                        options={
                            "tools": [{
                                "type": "web_search",
                                "search_context_size": "low",
                            }]
                        },
                    ),
                    {"search_tool_call", "search_tool_result"},
                ),
            )
        if "image_generation" in cases:
            await run_case(
                "image_generation",
                lambda: require_content_types(
                    client.get_response(
                        [Message("user", ["Generate a plain white square."])],
                        options={
                            "tools": [{
                                "type": "image_generation",
                                "size": "1024x1024",
                            }],
                        },
                    ),
                    {
                        "image_generation_tool_call",
                        "image_generation_tool_result",
                    },
                ),
            )
        if "code_interpreter" in cases:
            await run_case(
                "code_interpreter",
                lambda: client.get_response(
                    [Message("user", ["Use Python to calculate 17 * 23."])],
                    options={
                        "tools": [{
                            "type": "code_interpreter",
                            "container": {
                                "type": "auto",
                                "network_policy": {"type": "disabled"},
                            },
                        }],
                    },
                ),
            )
        if "shell" in cases:
            await run_case(
                "shell",
                lambda: client.get_response(
                    [
                        Message(
                            "user",
                            [
                                "Use the shell to run exactly "
                                "`printf codex-maf-shell-ok`."
                            ],
                        )
                    ],
                    options={
                        "tools": [{
                            "type": "shell",
                            "environment": {
                                "type": "container_auto",
                                "network_policy": {"type": "disabled"},
                            },
                        }],
                    },
                ),
            )
        if "file_search" in cases:
            await run_case(
                "file_search",
                lambda: client.get_response(
                    [Message("user", ["Search the test knowledge base."])],
                    options={
                        "tools": [{
                            "type": "file_search",
                            "vector_store_ids": [
                                "vs_codex_maf_probe_nonexistent"
                            ],
                            "max_num_results": 1,
                        }]
                    },
                ),
                CodexInvalidOptionError,
            )
        if "mcp" in cases:
            await run_case(
                "mcp",
                lambda: client.get_response(
                    [
                        Message(
                            "user",
                            ["Use the OpenAI documentation tool briefly."],
                        )
                    ],
                    options={
                        "tools": [{
                            "type": "mcp",
                            "server_label": "openai_docs",
                            "server_url": "https://developers.openai.com/mcp",
                            "allowed_tools": ["search_openai_docs"],
                            "require_approval": "never",
                        }]
                    },
                ),
                CodexInvalidOptionError,
            )
    finally:
        await client.aclose()
        await missing_model.aclose()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--case",
        action="append",
        choices=LIVE_CASES,
        help="Run only this case; repeat to select multiple cases.",
    )
    args = parser.parse_args()
    cases = set(args.case or LIVE_CASES)
    model = os.environ.get("CODEX_SUBSCRIPTION_MODEL")
    enabled = args.live and os.environ.get("CODEX_LIVE_TEST") == "1"
    if not enabled:
        for case in LIVE_CASES:
            if case not in cases:
                continue
            emit(case, "skipped", category="live_guard_disabled")
        return 0
    if not model:
        emit(
            "configuration",
            "skipped",
            category="CODEX_SUBSCRIPTION_MODEL_required",
        )
        return 2
    asyncio.run(live(model, cases))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
