from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import ChannelMessage
from tests.conftest import RecordingChannel
from tests.test_host import ArchiveAgent, _config, _wait_for_sent_count

if TYPE_CHECKING:
    from pathlib import Path


class Chat(RecordingChannel):
    config = SimpleNamespace(exposure=ChannelExposure(operator_ids=frozenset({"owner"})))

    async def ask(self, text: str, sender: str = "owner") -> str:
        assert self.handler
        count = len(self.sent)
        await self.handler(ChannelMessage("chat", text, sender))
        await _wait_for_sent_count(self, count + 1)
        return self.sent[-1][1]


async def test_participants_can_check_privacy_but_only_operators_can_change_it(
    tmp_path: Path,
) -> None:
    chat = Chat()
    agent = ArchiveAgent()
    config = _config(tmp_path, {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "test"})
    host = TalonHost(config=config, agent=agent, channels=[chat])
    await host.start()
    try:
        status = await chat.ask("/privacy", "guest")
        assert "Privacy is off" in status
        assert "Tracing is on" in status and "history is on" in status
        assert "operator" in await chat.ask("/privacy on", "guest")
        assert "/privacy on" in await chat.ask("/privacy maybe")
        enabled = await chat.ask("/privacy@Bot on")
        assert "Privacy is on" in enabled
        assert "Tracing is off" in enabled and "history is off" in enabled
        assert "Restart" in enabled and "external tools" in enabled
        assert "Privacy is on" in await chat.ask("/privacy", "guest")
        assert status in await chat.ask("/privacy off")
        assert not agent.requests
    finally:
        await host.stop()


async def test_private_turns_follow_resets_restarts_and_repeated_commands(tmp_path: Path) -> None:
    config = _config(tmp_path)
    chat = Chat()
    agent = ArchiveAgent()
    host = TalonHost(config=config, agent=agent, channels=[chat])
    await host.start()
    try:
        await chat.ask("normal")
        await chat.ask("/privacy off")
        await chat.ask("same normal")
        await chat.ask("/privacy on")
        await chat.ask("sensitive")
        await chat.ask("/privacy on")
        await chat.ask("follow-up")
        await chat.ask("/new")
        await chat.ask("fresh")
    finally:
        await host.stop()
    first, same, private, follow, fresh = agent.requests
    assert first.conversation_id == same.conversation_id != private.conversation_id
    assert private.conversation_id == follow.conversation_id != fresh.conversation_id
    assert private.private and follow.private and fresh.private
    assert "history_channel" not in private.metadata
    restarted = TalonHost(config=config, agent=agent, channels=[chat])
    await restarted.start()
    try:
        assert "Privacy is on" in await chat.ask("/privacy")
        await chat.ask("still private")
        assert "Tracing is off" in await chat.ask("/privacy off")
        await chat.ask("public")
        before, after = agent.requests[-2:]
        assert before.private and not after.private
        assert after.conversation_id not in {first.conversation_id, before.conversation_id}
        assert after.metadata["history_channel"] == "test"
    finally:
        await restarted.stop()
