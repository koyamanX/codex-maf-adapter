# Observability

The adapter uses the `codex_maf_adapter.chat_client` logger. Warning records for
HTTP failures and authentication retries include low-cardinality `extra` fields:
`event`, `provider`, `http_status`, `failure_category`, and (when applicable)
`retry_attempt`. Client close records are emitted at debug level.

Logs intentionally exclude request and response bodies, prompts, URLs, headers,
Bearer tokens, account IDs, and cookies. Applications should preserve that rule
when adding logging handlers or HTTP-client instrumentation.

Microsoft Agent Framework telemetry sees the provider as
`openai.codex_subscription`, the configured model through `client.model`, and
the normalized backend through `client.service_url()`. OAuth credentials are
excluded from serialized client configuration.
