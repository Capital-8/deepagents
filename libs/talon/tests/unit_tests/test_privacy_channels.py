"""Channel history must not reintroduce private replies after a restart."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import tracing_context

from deepagents_talon.channels.discord import (
    _DiscordContextMessage,
    _DiscordInboundMessage,
)
from deepagents_talon.channels.slack import _SlackFile
from deepagents_talon.channels.whatsapp import (
    WhatsAppChannel,
    WhatsAppChannelConfig,
    _BridgeTransport,
    _WhatsAppBridgeError,
)
from deepagents_talon.config import TalonConfig
from deepagents_talon.host import TalonHost
from deepagents_talon.runtime import DeepAgentRuntime
from tests.archive_helpers import make_runtime, make_saver
from tests.channels.test_slack import _mock_downloads, _response
from tests.channels.test_whatsapp import RecordingTransport
from tests.integration_tests import test_discord_host as discord, test_slack_host as slack
from tests.test_runtime import _RecordingToolModel
from tests.unit_tests.test_privacy_host import PrivateAgent

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from pathlib import Path

    from deepagents_talon.interfaces import ChannelAdapter, ChannelMessage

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
                for text, context in messages:
                    index = len(replies)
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


@pytest.fixture
def agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DeepAgentRuntime:
    model = _RecordingToolModel(responses=["noted"])
    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
    return DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        include_web_tools=False,
        skills=(),
        memory=(),
        env={"DEEPAGENTS_TALON_CONTEXT_SIZE": "30000"},
    )


async def test_slack_dm_declines_private_attachments_before_saving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: DeepAgentRuntime
) -> None:
    host, gateway = slack._host(tmp_path)
    host.agent = agent
    requests = _mock_downloads(monkeypatch, [_response(b"secret-file")])
    responder = slack.CapturingResponder()
    await host.start()
    try:
        await gateway.handle_command(
            slack._SlackInboundCommand(
                command="privacy",
                argument="on",
                channel_id="D1",
                sender_id="UOP",
                trigger_id="t1",
                responder=responder,
            )
        )
        assert "Privacy is on" in responder.sends[0]
        file = _SlackFile("F1", "https://files.slack.com/a", "notes.txt", "text/plain", 11)
        await gateway.handle_message(
            slack._SlackInboundMessage(
                channel_id="D1",
                ts="1.0",
                thread_ts=None,
                sender_id="UOP",
                text="read",
                is_dm=True,
                files=(file,),
            )
        )
        assert not requests
        assert "privacy" in gateway.posts[-1][1].lower()
    finally:
        await host.stop()


async def test_whatsapp_saves_only_normal_media_in_a_single_batch(
    tmp_path: Path, agent: DeepAgentRuntime
) -> None:
    downloads: list[object] = []
    complete = asyncio.Event()

    class Bridge(RecordingTransport):
        async def post(self, path: str, payload: dict[str, object]) -> object:
            if path == "/download-media":
                downloads.append(payload["message_id"])
                if payload["message_id"] == "normal":
                    complete.set()
                return {"media_paths": ["photo.jpg"], "media_mime_types": ["image/jpeg"]}
            return await super().post(path, payload)

    sender = {
        "chat_id": "chat",
        "media_type": "text",
        "from_self": True,
        "self_chat": True,
        "user_id": "owner",
    }
    photo = {**sender, "has_media": True, "media_type": "image"}
    transport = Bridge(
        [
            {**sender, "text": "/privacy on"},
            {**photo, "message_id": "private"},
            {**sender, "text": "/privacy off"},
            {**photo, "message_id": "normal"},
        ]
    )
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path / "session"), transport=transport
    )
    config = TalonConfig.from_env({"AGENT_ASSISTANT_ID": "assistant"}, base_home=tmp_path)
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        await asyncio.wait_for(complete.wait(), timeout=5)
    finally:
        await host.stop()
    assert downloads == ["normal"]
    assert "attachments" in str(transport.posts).lower()


@pytest.mark.parametrize("provider", ["slack", "discord"])
async def test_delayed_thread_message_cannot_cross_privacy_exit(
    tmp_path: Path, provider: str
) -> None:
    host, gateway, send = _thread_sender(tmp_path, provider)
    agent = PrivateAgent()
    host.agent = agent
    release = asyncio.Event()

    async def delayed_history(*args: str) -> list[object]:
        if args[-1] == "2":
            await release.wait()
        return []

    gateway.thread_context = delayed_history
    await host.start()
    try:
        await send("1", "/privacy on")
        pending = asyncio.create_task(send("2", "sensitive"))
        await discord._drain()
        await send("3", "/privacy off")
        release.set()
        await pending
        await discord._drain()
        replies = gateway.posts if isinstance(gateway, slack.StubGateway) else gateway.sent_text
        assert "Privacy is off" in replies[-1][1]
        assert [request.private for request in agent.requests] == [True]
    finally:
        release.set()
        await host.stop()


def _thread_sender(
    tmp_path: Path, provider: str
) -> tuple[
    TalonHost, slack.StubGateway | discord.StubGateway, Callable[[str, str], Awaitable[None]]
]:
    if provider == "slack":
        host, gateway = slack._host(tmp_path)
        return (
            host,
            gateway,
            lambda ts, text: gateway.handle_message(
                slack._mention(ts, thread_ts="1700000000.000000", text=text)
            ),
        )
    host, gateway, _ = discord._host(tmp_path)
    return (
        host,
        gateway,
        lambda ts, text: gateway._handle_message(
            _DiscordInboundMessage(
                "101",
                ts,
                "op-1",
                text,
                is_dm=False,
                from_self=False,
                mentioned=True,
                history_chat="100",
                parent_id="100",
            )
        ),
    )


async def test_discord_channel_privacy_requires_a_dm_or_existing_thread(tmp_path: Path) -> None:
    host, gateway, _ = discord._host(tmp_path)
    host.agent = PrivateAgent()
    responder = discord.CapturingResponder()
    gateway.create_thread = AsyncMock(side_effect=OSError)
    await host.start()
    try:
        await gateway._handle_interaction(
            discord._DiscordInboundInteraction(
                "privacy", "100", "op-1", "1", is_dm=False, responder=responder, argument="on"
            )
        )
        await gateway._handle_message(
            _DiscordInboundMessage(
                "100", "2", "op-1", "/privacy on", is_dm=False, from_self=False, mentioned=True
            )
        )
        assert "DM or an existing thread" in responder.rejects[0]
        assert "DM or an existing thread" in gateway.sent_text[-1][1]
    finally:
        await host.stop()


async def test_whatsapp_download_allows_slow_media_without_delaying_other_calls() -> None:
    async def bridge(request: httpx.Request) -> httpx.Response:
        if request.extensions["timeout"]["read"] < 60:
            msg = "slow media"
            raise httpx.ReadTimeout(msg)
        return httpx.Response(200, json={"media_paths": ["photo.jpg"]})

    transport = _BridgeTransport(
        base_url="http://127.0.0.1:3000", timeout=10, transport=httpx.MockTransport(bridge)
    )
    try:
        downloaded = await transport.post("/download-media", {"message_id": "normal"})
        assert downloaded == {"media_paths": ["photo.jpg"]}
        with pytest.raises(_WhatsAppBridgeError):
            await transport.get("/health")
    finally:
        await transport.aclose()


async def test_whatsapp_slow_media_preserves_chat_order_without_stalling_other_chats(
    tmp_path: Path,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    other = asyncio.Event()
    complete = asyncio.Event()
    received: list[str] = []

    class Bridge(RecordingTransport):
        async def post(self, path: str, payload: dict[str, object]) -> object:
            if path == "/download-media":
                started.set()
                await release.wait()
                return {"media_paths": ["photo.jpg"], "media_mime_types": ["image/jpeg"]}
            return await super().post(path, payload)

    async def receive(message: ChannelMessage) -> None:
        received.append(message.text)
        if message.text == "other":
            other.set()
        if message.text == "later":
            complete.set()

    sender = {"chat_id": "chat", "from_self": True, "self_chat": True, "user_id": "owner"}
    photo = {**sender, "text": "photo", "message_id": "1", "has_media": True, "media_type": "image"}
    transport = Bridge([photo])
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path / "session", poll_interval_seconds=0.01),
        transport=transport,
    )
    channel.set_message_handler(receive)
    await channel.start()
    try:
        await asyncio.wait_for(started.wait(), 2)
        transport.messages.extend(
            [
                {**sender, "text": "later"},
                {**sender, "chat_id": "another", "text": "other"},
            ]
        )
        await asyncio.wait_for(other.wait(), 2)
        assert received == ["other"]
        release.set()
        await asyncio.wait_for(complete.wait(), 2)
        assert received == ["other", "photo", "later"]
    finally:
        release.set()
        await channel.stop()
