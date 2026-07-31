import asyncio
import os

from agent_framework import Agent, InMemoryHistoryProvider

from codex_maf_adapter import CodexSubscriptionChatClient


async def main() -> None:
    model = os.environ.get("CODEX_SUBSCRIPTION_MODEL")
    if not model:
        raise SystemExit(
            "Set CODEX_SUBSCRIPTION_MODEL to a model available to your Codex account."
        )

    client = CodexSubscriptionChatClient(model=model)
    agent = Agent(
        client=client,
        id="codex-subscription-chat-agent",
        name="CodexSubscriptionChatAgent",
        instructions=(
            "You are a concise software-engineering assistant. "
            "This first exercise does not use host tools."
        ),
        default_options={
            # MAF owns history. Do not create a provider-managed conversation.
            "store": False,
            # Preserve opaque reasoning state when the backend returns it so
            # stateless multi-turn requests can round-trip through MAF history.
            "include": ["reasoning.encrypted_content"],
        },
    )

    session = agent.create_session(session_id="codex-subscription-handson")

    async with agent:
        first = await agent.run(
            "Remember that the project codename is Aurora. Reply with one sentence.",
            session=session,
        )
        print("FIRST:", first.text)

        second = await agent.run(
            "What is the project codename? Reply with only the codename.",
            session=session,
        )
        print("SECOND:", second.text)

    history = session.state.get(InMemoryHistoryProvider.DEFAULT_SOURCE_ID, {})
    messages = history.get("messages", [])
    print("MAF HISTORY MESSAGE COUNT:", len(messages))
    print("SERVICE SESSION ID:", session.service_session_id)


if __name__ == "__main__":
    asyncio.run(main())
