"""Channel history must not reintroduce private replies after a restart."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import tracing_context

from deepagents_talon.channels.discord import (
    _DiscordContextMessage,
    _DiscordInboundMessage,
)
from deepagents_talon.config import TalonConfig
from deepagents_talon.host import TalonHost
from tests.archive_helpers import make_runtime, make_saver
from tests.integration_tests import test_discord_host as discord, test_slack_host as slack
from tests.test_runtime import _RecordingToolModel

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from pathlib import Path

    from deepagents_talon.interfaces import ChannelAdapter

    type Thread = tuple[
        ChannelAdapter, Callable[[str, str], Awaitable[None]], Sequence[tuple[str | None, ...]]
    ]


def _slack_thread(tmp_path: Path) -> Thread:
    host, gateway = slack._host(tmp_path)

    async def send(text: str, context: str) -> None:
        gateway.context = [("UOP", context)]
        await gateway.handle_message(
            slack._mention(
                f"1700000000.{len(gateway.posts) + 1:06}", thread_ts="1700000000.000000", text=text
            )
        )

    return host.channels[0], send, gateway.posts


def _discord_thread(tmp_path: Path) -> Thread:
    _, gateway, channel = discord._host(tmp_path)

    async def send(text: str, context: str) -> None:
        gateway.thread_context = AsyncMock(
            return_value=[_DiscordContextMessage("op-1", context, from_bot=False)]
        )
        await gateway._handle_message(
            _DiscordInboundMessage(
                channel_id="101",
                message_id=str(len(gateway.sent_text) + 1),
                sender_id="op-1",
                text=text,
                is_dm=False,
                from_self=False,
                mentioned=True,
                history_chat="100",
                parent_id="100",
            )
        )

    return channel, send, gateway.sent_text


@pytest.mark.parametrize("thread", [_slack_thread, _discord_thread])
async def test_shared_thread_replay_after_privacy_exit_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, thread: Callable[[Path], Thread]
) -> None:
    model = _RecordingToolModel(responses=["noted"])
    client = Mock()
    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    env = {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "key",
        "DEEPAGENTS_TALON_CONTEXT_SIZE": "30000",
    }
    config = TalonConfig.from_env({"AGENT_ASSISTANT_ID": "assistant", **env}, base_home=tmp_path)

    async def run(*messages: tuple[str, str]) -> None:
        channel, send, replies = thread(tmp_path)
        async with make_saver(tmp_path / "history.sqlite") as saver:
            runtime = make_runtime(saver, tmp_path)
            runtime.env.update(env)
            host = TalonHost(config=config, agent=runtime, channels=[channel])
            await host.start()
            try:
                for index, (text, context) in enumerate(messages):
                    await send(text, context)
                    async with asyncio.timeout(10):
                        while True:
                            if len(replies) > index:
                                break
                            await asyncio.sleep(0.01)
            finally:
                await host.stop()

    with tracing_context(client=client):
        await run(
            ("before", "public-reply"),
            ("/privacy on", ""),
            ("/privacy off", "private-reply"),
            ("after-exit", "private-reply"),
        )
        await run(("normal-again", "private-reply"))
    await asyncio.to_thread(wait_for_all_tracers)
    assert "public-reply" in str(model.seen[0])
    assert "after-exit" in str(model.seen[-2])
    assert "normal-again" in str(model.seen[-1])
    assert "private-reply" not in str(model.seen)
    traces = str(client.mock_calls)
    assert "normal-again" in traces
    assert "private-reply" not in traces
