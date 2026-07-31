# Compatibility and operational notes

This document describes the adapter as tested in this repository. It is not a
compatibility promise from OpenAI, ChatGPT, or Microsoft.

## Live smoke record

On 2026-07-30 and 2026-07-31, the guarded live probes ran with `gpt-5.5`:

- one standalone text response;
- the first turn of a stateless MAF-history session;
- a second turn that recalled the nonce from local history.

The run recorded only safe metadata. Single and parallel function calls, bounded
tool failure, strict raw-mapping and Pydantic structured output, streamed
structured output, and stateless two-turn replay also passed live. The first raw
mapping probe omitted `additionalProperties: false` and received HTTP 400; the
corrected strict schema passed.
Tiny PNG, minimal PDF, a nonexistent model, and allow-listed web search were
initially rejected because of invalid fixtures or outdated wire details. A valid
64x64 PNG passed. Inline PDF passed after the adapter supplied the backend-required
filename. Current `web_search` and image generation passed. Code interpreter and
hosted shell received HTTP 400. A nonexistent model is returned as HTTP 400 with
a model-specific detail and is classified accordingly. Invalid temperature is
classified before network I/O.

## Feature matrix

Status meanings:

- **Supported**: intentionally implemented by this adapter.
- **Tested**: covered by an automated test in this repository.
- **Unsupported**: intentionally rejected or outside the adapter's design.
- **Unverified**: inherited or potentially accepted, but not confirmed against
  the live backend. Do not rely on it in production.

| Capability | Status | Notes |
| --- | --- | --- |
| Text messages | Supported | Uses the Responses-format MAF client. |
| System instructions as developer messages | Tested | Rewritten for the Codex backend. |
| Non-streaming `get_response` | Tested | The adapter drains the required SSE stream. |
| Streaming response | Supported | Transport is always streaming. Adapter `aclose()` drain and idempotency passed live. |
| Stateless history replay | Supported | MAF owns and resends conversation history. |
| Provider-side stored conversations | Unsupported | `store=True` and provider conversation identifiers are rejected. |
| OAuth token loading and expiry refresh | Tested | Reads Codex-managed `auth.json`; secrets are not serialized. |
| Retry after HTTP 401/403 | Tested | Refreshes and replays a buffered request once. |
| Safe client serialization round trip | Tested | Credential injection is required when restoring a specific credential. |
| Function/tool calls | Supported | Mock-covered and live-verified for one call and bounded failure handling. |
| Parallel tool calls | Supported | Mock-covered and live-verified with two correlated calls. |
| Structured output / JSON Schema | Supported | Strict mapping, Pydantic, and streaming passed live. Strict schemas must disallow additional properties. |
| Image or file input | Supported | Valid PNG and inline PDF passed live; inline files receive an anonymous filename required by this backend. |
| Reasoning encrypted content | Tested | Stateless encrypted-content replay is covered; live compatibility can change. |
| Citations and annotations | Unverified | No compatibility guarantee. |
| Background responses and continuation tokens | Unsupported | Conflict with the stateless design and are not implemented. |
| Prompt caching and compaction | Unverified | Provider behavior is not guaranteed. |
| Windows and non-POSIX systems | Unsupported | Current target is Linux/WSL only. |
| Web search built-in | Supported | Current `web_search` mapping passed live; explicit experimental allowlist is required. |
| Image generation built-in | Supported | Minimal generation passed live; explicit experimental allowlist is required. |
| Code interpreter / hosted shell | Unsupported | Public Responses mappings received HTTP 400 from the subscription backend. |
| File search / hosted MCP | Unsupported | File search received a tool-specific HTTP 400 and the backend has no vector-store management route. Hosted MCP received HTTP 400 even with the public OpenAI Docs HTTPS endpoint. |
| Stream failure classification | Tested | Missing terminal events and failed responses raise a protocol error; incomplete responses remain terminal responses. |

An option not marked Supported should be treated as unavailable until an
integration test demonstrates it. Backend acceptance alone does not establish a
stable contract.

## Error categories

| Exception | Caller action |
| --- | --- |
| `ChatClientInvalidAuthException` | Reauthenticate or verify account access. |
| `CodexModelUnavailableError` | Select a model available to the account. |
| `CodexRateLimitError` | Back off and check subscription or service limits. |
| `CodexInvalidOptionError` | Remove the rejected option or unsupported provider tool. |
| `CodexTransientError` | Retry with bounded backoff. |
| `CodexBackendProtocolError` | Treat as a backend compatibility or malformed-stream failure. |

Adapter exceptions expose only a status and a validated request ID where available.
The raw backend exception is not chained because it can contain response bodies or
request details.

## Experimental service boundary

The adapter calls the ChatGPT Codex backend, not the public OpenAI API endpoint.
It relies on authentication state created and managed by Codex software. The
endpoint, request fields, available models, limits, and behavior can change
independently of this package.

A ChatGPT subscription and OpenAI API usage are separate service and billing
contexts. This adapter does not convert a ChatGPT subscription into public API
credits, and it should not be used as a general replacement for an API key.
Confirm that your intended use complies with the terms and policies applicable
to your account and organization.

## Security

- Treat `auth.json` as a secret. Do not commit, copy into an image, attach to bug
  reports, or include it in logs.
- Keep the file private to the account running the adapter. On POSIX systems the
  adapter fails closed if group or other permission bits are present.
- Serialized clients omit OAuth credentials, the Codex home path, and sensitive
  request headers. Review any custom headers before persisting configuration.
- Request bodies are buffered in memory for a possible authentication retry.
  Set application-level input limits for untrusted or very large input.
- MAF `ResponseStream` currently has no public `aclose()`. This adapter returns
  `CodexResponseStream`, whose idempotent `aclose()` drains the remaining events
  using only MAF's public async-iteration contract.
- Logs should contain status and diagnostic metadata, not tokens or request
  bodies. Apply the same rule to HTTP debug logging and telemetry exporters.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `Codex auth file not found` | Log in with Codex and check `CODEX_HOME`. |
| File permissions are too broad | On POSIX, run `chmod 600 ~/.codex/auth.json` (adjust the path for `CODEX_HOME`). |
| ChatGPT OAuth mode required | Log in with ChatGPT rather than configuring only an API key. |
| Refresh did not replace the token | Log in again; the stored refresh state may no longer be valid. |
| HTTP 401/403 after one retry | Check account access, workspace/account selection, and reauthenticate. |
| HTTP 400 or an unknown response field | The model or option may be unsupported, or the experimental backend may have changed. Reduce to a text-only request and enable safe status-level logging. |
| HTTP 429 or service unavailable | Respect server retry guidance and account limits. Repeated retries do not create additional entitlement. |
| Build command reports missing `build` | Run `python -m pip install ".[build]"`, then retry. |
| Offline smoke install cannot resolve dependencies | Pre-download the project and dependency wheels, then pass that directory with `--wheelhouse`. |

Do not include `auth.json`, bearer tokens, cookies, complete request bodies, or
private prompts when opening an issue.

## Opt-in live smoke test

`scripts/live_smoke.py` is intentionally separate from unit tests. It makes
three short requests: one standalone text request and two turns whose history is
owned by MAF. The additional guarded probe scripts cover structured output,
function calls, media input, provider tools, and error classification, as
recorded in the feature matrix above.

Two configuration conditions guard network access:

1. `CODEX_SUBSCRIPTION_MODEL` must be set.
2. Either `--live` must be passed or `CODEX_LIVE_TEST=1` must be set.

Use `--dry-run` to validate the model and report whether the live opt-in is
enabled. Dry-run does not instantiate the credential, read `auth.json`, or use
the network. Normal output contains only step status, the configured model, and
allow-listed aggregate usage counters. Response text is hidden unless
`--print-response` is explicitly passed.

The CI live job is available only through a manual `workflow_dispatch`. It is
not reachable from a `pull_request` event, so fork pull requests cannot cause
the job to consume its protected environment secret. Store a base64-encoded
`auth.json` as the `CODEX_AUTH_JSON_B64` environment secret and the model as the
`CODEX_SUBSCRIPTION_MODEL` environment variable. Apply environment reviewers
and access restrictions appropriate to the repository.
