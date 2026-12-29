from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import ChannelMessage, ChannelStatus, SendResult
from tests.conftest import RecordingChannel
from tests.test_host import (
    ArchiveAgent,
    BackgroundAgent,
    CancellationResistantAgent,
    ExplodingAgent,
    _config,
    _wait_for_request,
    _wait_for_sent_count,
)

if TYPE_CHECKING:
    from pathlib import Path


class PrivateSupport:
    async def recover_private(self, conversation_id: str) -> None:
        pass

    async def discard_private(self, conversation_id: str) -> None:
        pass


class PrivateAgent(PrivateSupport, ArchiveAgent):
    pass


class WorkerAgent(PrivateSupport, BackgroundAgent):
    pass


class FailingPrivateAgent(PrivateSupport, ExplodingAgent):
    pass


class StuckAgent(PrivateSupport, CancellationResistantAgent):
    pass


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
    agent = PrivateAgent()
    config = _config(tmp_path, {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "test"})
    host = TalonHost(config=config, agent=agent, channels=[chat])
    await host.start()
    try:
        status = await chat.ask("/privacy", "guest")
        assert "Privacy is off" in status
        assert "Tracing is on" in status
        assert "history is on" in status
        assert "operator" in await chat.ask("/privacy on", "guest")
        assert "/privacy on" in await chat.ask("/privacy maybe")
        enabled = await chat.ask("/privacy@Bot on")
        assert "Privacy is on" in enabled
        assert "Tracing is off" in enabled
        assert "history is off" in enabled
        assert "Restart" in enabled
        assert "external tools" in enabled
        assert "Privacy is on" in await chat.ask("/privacy", "guest")
        assert status in await chat.ask("/privacy off")
        assert not agent.requests
    finally:
        await host.stop()


async def test_private_turns_follow_resets_restarts_and_repeated_commands(tmp_path: Path) -> None:
    config = _config(tmp_path)
    chat = Chat()
    agent = PrivateAgent()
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
    assert private.private
    assert follow.private
    assert fresh.private
    assert "history_channel" not in private.metadata
    assert first.file_handler is not None
    assert private.file_handler is None
    restarted = TalonHost(config=config, agent=agent, channels=[chat])
    await restarted.start()
    try:
        assert "Privacy is on" in await chat.ask("/privacy")
        await chat.ask("still private")
        assert "Tracing is off" in await chat.ask("/privacy off")
        await chat.ask("public")
        before, after = agent.requests[-2:]
        assert before.private
        assert not after.private
        assert after.conversation_id not in {first.conversation_id, before.conversation_id}
        assert after.metadata["history_channel"] == "test"
    finally:
        await restarted.stop()


async def test_failed_switch_keeps_previous_mode_until_retry(tmp_path: Path) -> None:
    config = _config(tmp_path)
    chat = Chat()
    agent = PrivateAgent()
    host = TalonHost(config=config, agent=agent, channels=[chat])
    await host.start()
    try:
        await chat.ask("/privacy on")
        path = config.conversation_state_path
        saved = path.rename(path.with_suffix(".bak"))
        path.mkdir()
        assert "Could not" in await chat.ask("/privacy off")
        assert "Privacy is on" in await chat.ask("/privacy")
        await chat.ask("still private")
        assert agent.requests[-1].private
        path.rmdir()
        saved.rename(path)
        assert "Privacy is off" in await chat.ask("/privacy off")
        await chat.ask("restored")
        assert not agent.requests[-1].private
    finally:
        await host.stop()


async def test_switch_cancels_private_turn_worker_and_expected_reply(tmp_path: Path) -> None:
    chat = Chat()
    agent = WorkerAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[chat])
    await host.start()
    try:
        await chat.ask("/privacy on")
        await chat.receive("block")
        await _wait_for_request(agent, "block")
        session = agent.requests[-1].conversation_id
        agent.background.expect(session, 60)
        assert agent.background.deliver(session, "Worker", "sensitive result")
        assert "Privacy is on" in await chat.ask("/privacy")
        assert "Privacy is on" in await chat.ask("/privacy on")
        assert agent.background.expects(session)
        assert "Privacy is off" in await chat.ask("/privacy off")
        assert not agent.background.expects(session)
        assert not agent.background.results(session)
        assert session not in agent.recoveries
        assert await chat.ask("normal") == "reply:normal"
        assert not agent.requests[-1].private
        assert not any("sensitive result" in text for _, text in chat.sent)
    finally:
        await host.stop()


async def test_private_failures_stay_out_of_logs_and_durable_goal_commands(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    chat = Chat()
    agent = FailingPrivateAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[chat])
    await host.start()
    try:
        await chat.ask("/privacy on")
        await chat.ask("private input")
        assert "sensitive upstream detail" not in caplog.text
        assert "privacy" in await chat.ask("/goal store sensitive input")
        assert "privacy" in await chat.ask("/status")
        assert len(agent.requests) == 1
    finally:
        await host.stop()


async def test_unknown_channel_identity_blocks_turns(tmp_path: Path) -> None:
    chat = Chat()
    agent = PrivateAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[chat])
    await host.start()
    try:
        await chat.ask("/privacy on")
        chat.status_report = ChannelStatus(provider="", connected=False, detail="unknown")
        assert "privacy" in await chat.ask("sensitive")
        assert not agent.requests
    finally:
        await host.stop()


async def test_cancel_timeout_keeps_private_turn_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("deepagents_talon.host._CANCEL_TIMEOUT_SECONDS", 0.01)
    chat = Chat()
    agent = StuckAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[chat])
    await host.start()
    try:
        await chat.ask("/privacy on")
        await chat.receive("block")
        await _wait_for_request(agent, "block")
        assert "Could not stop" in await chat.ask("/privacy off")
        assert "Privacy is on" in await chat.ask("/privacy")
        assert "Could not stop" in await chat.ask("another turn")
        assert len(agent.requests) == 1
    finally:
        agent.released.set()
        await host.stop()


async def test_runtime_without_private_support_cannot_confirm_or_resume_private_turns(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    chat = Chat()
    agent = ArchiveAgent()
    host = TalonHost(config=config, agent=agent, channels=[chat])
    await host.start()
    try:
        assert "unavailable" in await chat.ask("/privacy on")
    finally:
        await host.stop()
    supported = TalonHost(config=config, agent=PrivateAgent(), channels=[chat])
    await supported.start()
    try:
        assert "text only" in await chat.ask("/privacy on")
    finally:
        await supported.stop()
    restarted = TalonHost(config=config, agent=agent, channels=[chat])
    await restarted.start()
    try:
        assert "unavailable" in await chat.ask("sensitive")
        assert not agent.requests
        assert "Privacy is off" in await chat.ask("/privacy off")
    finally:
        await restarted.stop()


async def test_text_metadata_is_not_an_attachment(tmp_path: Path) -> None:
    chat = Chat("whatsapp")
    agent = PrivateAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[chat])
    await host.start()
    try:
        await chat.ask("/privacy on")
        await host.receive_message(
            chat, ChannelMessage("chat", "text", "owner", metadata={"media_type": "chat"})
        )
        await _wait_for_sent_count(chat, 2)
        assert chat.sent[-1] == ("chat", "reply:text")
    finally:
        await host.stop()


async def test_failed_interruption_recovery_does_not_confirm_a_switch(tmp_path: Path) -> None:
    class BrokenRecovery(PrivateAgent):
        async def recover_private(self, conversation_id: str) -> None:
            msg = f"repair failed for {conversation_id}"
            raise RuntimeError(msg)

    chat = Chat()
    agent = BrokenRecovery()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[chat])
    await host.start()
    try:
        await chat.ask("/privacy on")
        await chat.receive("block")
        await _wait_for_request(agent, "block")
        assert "Could not" in await chat.ask("/privacy off")
        assert "Privacy is on" in await chat.ask("/privacy")
        assert "Privacy is off" in await chat.ask("/privacy off")
    finally:
        await host.stop()


@pytest.mark.parametrize("failed", ["Leaving privacy mode", "Privacy is off"])
async def test_undelivered_exit_keeps_privacy_across_restart(tmp_path: Path, failed: str) -> None:
    class UnreachableChat(Chat):
        async def send_message(self, conversation_id: str, text: str) -> SendResult:
            if failed in text:
                return SendResult(success=False)
            return await super().send_message(conversation_id, text)

    chat = UnreachableChat()
    config = _config(tmp_path)
    agent = PrivateAgent()
    host = TalonHost(config=config, agent=agent, channels=[chat])
    await host.start()
    try:
        await chat.ask("/privacy on")
        await host.receive_message(chat, ChannelMessage("chat", "/privacy off", "owner"))
        await chat.ask("sensitive")
        assert agent.requests[-1].private
    finally:
        await host.stop()
    restarted = TalonHost(config=config, agent=agent, channels=[chat])
    await restarted.start()
    try:
        assert "Privacy is on" in await chat.ask("/privacy")
    finally:
        await restarted.stop()


async def test_failed_exit_write_never_announces_normal_mode(tmp_path: Path) -> None:
    config = _config(tmp_path)

    class StorageFailure(Chat):
        async def send_message(self, conversation_id: str, text: str) -> SendResult:
            if len(self.sent) == 1:
                path = config.conversation_state_path
                path.rename(path.with_suffix(".bak"))
                path.mkdir()
            return await super().send_message(conversation_id, text)

    chat = StorageFailure()
    host = TalonHost(config=config, agent=PrivateAgent(), channels=[chat])
    await host.start()
    try:
        await chat.ask("/privacy on")
        assert "Could not" in await chat.ask("/privacy off")
        assert all("Privacy is off" not in text for _, text in chat.sent)
        assert "Privacy is on" in await chat.ask("/privacy")
    finally:
        await host.stop()
