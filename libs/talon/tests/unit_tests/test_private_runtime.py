"""Exercise private turns through Talon's real graph, storage and tracing boundaries."""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from contextvars import Context
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.caches import InMemoryCache
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tracers.context import tracing_v2_enabled
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langsmith import tracing_context, utils as langsmith_utils

from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.history.records import ArchiveScope
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    ChannelMessage,
    SendResult,
    ToolApprovalRequest,
)
from deepagents_talon.runtime import DeepAgentRuntime
from tests.test_host import _config, _wait_for_sent_count
from tests.test_runtime import _RecordingToolModel
from tests.unit_tests.test_history_content import CountingEmbeddings, reopen
from tests.unit_tests.test_history_vectors import vector_store
from tests.unit_tests.test_hooks import configure_hooks
from tests.unit_tests.test_privacy_host import Chat
from tests.unit_tests.test_tool_approval_runtime import ToolModel, call

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from langchain_core.language_models import BaseChatModel
    from langchain_core.outputs import LLMResult

    from deepagents_talon.history.archive import StoreConversationArchive


@asynccontextmanager
async def private_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: BaseChatModel,
    saver: InMemorySaver | None = None,
    middleware: tuple[AgentMiddleware, ...] = (),
) -> AsyncIterator[DeepAgentRuntime]:
    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
    client = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        checkpointer=saver,
        middleware=middleware,
        include_web_tools=False,
        env={
            "DEEPAGENTS_TALON_CONTEXT_SIZE": "30000",
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "key",
            "DEEPAGENTS_TALON_VERBOSITY": "3",
        },
    )
    await runtime.start()
    try:
        with tracing_context(enabled=True, client=client), tracing_v2_enabled(client=client):
            yield runtime
    finally:
        await runtime.stop()
    await asyncio.to_thread(wait_for_all_tracers)
    client.create_run.assert_not_called()


async def test_memory_only_recovery_and_discard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _RecordingToolModel(responses=["private-answer", "followed", "fresh"])
    saver = InMemorySaver()
    async with private_runtime(tmp_path, monkeypatch, model, saver) as runtime:
        await runtime.recover_private("chat")
        await runtime.invoke(AgentRequest("chat", "private-input", private=True))
        assert "Task interrupted" not in str(model.seen[-1])
        assert await saver.aget_tuple({"configurable": {"thread_id": "chat"}}) is None
        await runtime.recover_private("chat")
        await runtime.invoke(AgentRequest("chat", "continue", private=True))
        assert "private-input" in str(model.seen[-1])
        assert "private-answer" in str(model.seen[-1])
        assert "Task interrupted" in str(model.seen[-1])
        await runtime.discard_private("chat")
        await runtime.invoke(AgentRequest("chat", "again", private=True))
        assert "private-" not in str(model.seen[-1])


async def test_private_mode_declines_required_hooks_before_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _RecordingToolModel(responses=["bypassed hook"])
    async with private_runtime(tmp_path, monkeypatch, model) as runtime:
        events = configure_hooks(tmp_path, ["Stop"])
        result = await runtime.invoke(AgentRequest("chat", "sensitive", private=True))
        assert "hook" in result.text
        assert "privacy" in result.text
        assert not model.seen
        assert not events.exists()


async def test_private_retry_and_approval_resume_never_trace_or_log_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class RetryOnce(ToolModel):
        failed: bool = False

        async def agenerate(self, *args: object, **kwargs: object) -> LLMResult:
            if not self.failed:
                self.failed = True
                msg = "private-error"
                raise ConnectionError(msg)
            return await super().agenerate(*args, **kwargs)

    model = RetryOnce(
        responses=[call("send_message", text="private-tool"), AIMessage(content="done")]
    )
    approved = []
    sent = []

    async def approve(request: ToolApprovalRequest) -> str:
        assert not sent
        approved.extend(action["name"] for action in request.action_requests)
        return "approve"

    async def deliver(text: str) -> SendResult:
        sent.append(text)
        return SendResult(success=True)

    async with private_runtime(tmp_path, monkeypatch, model) as runtime:
        result = await runtime.invoke(
            AgentRequest(
                "chat",
                "private-input",
                private=True,
                approval_handler=approve,
                message_handler=deliver,
            )
        )
        assert result.text == "done"
        assert approved == ["send_message"]
        assert sent == ["private-tool"]
    assert "private-" not in caplog.text


class RecordingEmbeddings(CountingEmbeddings):
    def __init__(self) -> None:
        super().__init__()
        self.delivered = threading.Event()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = super().embed_documents(texts)
        if "after-answer" in texts:
            self.delivered.set()
        return vectors


def pausing_model(
    entered: asyncio.Event, release: asyncio.Event, inputs: list[list[BaseMessage]]
) -> ToolModel:
    # Keep the script and recording out of the model serialized in normal traces.
    replies = iter(
        [
            "before-answer",
            "sibling-answer",
            "talon-sensitive-answer",
            "talon-sensitive-followed",
            "after-answer",
        ]
    )

    class PausingModel(ToolModel):
        async def agenerate(self, messages: list[list[BaseMessage]], **kwargs: object) -> LLMResult:
            if "talon-sensitive-question" in messages[0][-1].text:
                entered.set()
                await release.wait()
            inputs.extend(messages)
            model = ToolModel(responses=[AIMessage(content=next(replies))])
            return await model.agenerate(messages, **kwargs)

    return PausingModel(responses=[])


@asynccontextmanager
async def storage(
    tmp_path: Path, embeddings: RecordingEmbeddings
) -> AsyncIterator[tuple[AsyncSqliteSaver, StoreConversationArchive]]:
    async with (
        AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as saver,
        vector_store("sqlite", tmp_path / "vectors.sqlite", embeddings) as store,
        reopen(tmp_path / "history.sqlite", store) as archive,
    ):
        yield saver, archive


@pytest.mark.parametrize("tracing", [True, False])
async def test_sibling_threads_share_archive_but_not_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, tracing: bool
) -> None:
    client = Mock()
    embeddings = RecordingEmbeddings()
    scope = ArchiveScope(talon_history_channel="slack", talon_history_chat="C123")
    await run_siblings(tmp_path, monkeypatch, client, embeddings, tracing=tracing)
    await asyncio.to_thread(wait_for_all_tracers)
    traces = str(client.method_calls)
    assert "talon-sensitive-" not in traces
    assert bool(client.create_run.call_count) is tracing
    async with storage(tmp_path, embeddings) as (saver, archive):
        saved = str([record async for record in saver.alist(None)])
        entries = str(await archive.entries(scope, limit=20))
    for records in [saved, entries, str(embeddings.documents), *([traces] if tracing else [])]:
        assert "talon-sensitive-" not in records
        for prefix in ("before", "after", "sibling"):
            assert f"{prefix}-question" in records
            assert f"{prefix}-answer" in records
    assert_no_private_artifacts(tmp_path)


async def run_siblings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: Mock,
    embeddings: RecordingEmbeddings,
    *,
    tracing: bool,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    inputs: list[list[BaseMessage]] = []
    model = pausing_model(entered, release, inputs)
    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    config = _config(
        tmp_path,
        {
            "DEEPAGENTS_TALON_CONTEXT_SIZE": "30000",
            "LANGSMITH_TRACING": str(tracing).lower(),
            "LANGSMITH_API_KEY": "key",
        },
    )
    channel = Chat(provider="slack")
    (tmp_path / "hooks.json").write_text('{"hooks": {}}')
    async with storage(tmp_path, embeddings) as (saver, archive):
        runtime = DeepAgentRuntime(
            model="test:model",
            assistant_dir=tmp_path,
            include_web_tools=False,
            env=config.env,
            checkpointer=ConversationSaver(saver, archive=archive),
        )
        host = TalonHost(config=config, agent=runtime, channels=[channel])

        with tracing_context(client=client, enabled=tracing):
            await host.start()
            try:
                await run_conversations(host, channel, entered, release, inputs)
                assert await asyncio.to_thread(embeddings.delivered.wait, 3)
            finally:
                await host.stop()


def assert_no_private_artifacts(tmp_path: Path) -> None:
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert b"talon-sensitive-" not in path.read_bytes(), path


async def run_conversations(
    host: TalonHost,
    channel: Chat,
    entered: asyncio.Event,
    release: asyncio.Event,
    inputs: list[list[BaseMessage]],
) -> None:
    async def send(text: str, thread: str = "one", *, wait: bool = True) -> None:
        count = len(channel.sent)
        await host.receive_message(
            channel, ChannelMessage(f"C123:{thread}", text, "owner", metadata={"is_dm": False})
        )
        if wait:
            await _wait_for_sent_count(channel, count + 1)

    await send("before-question")
    await send("/privacy on")
    await send("talon-sensitive-question", wait=False)
    await asyncio.wait_for(entered.wait(), 2)
    await send("sibling-question", "two")
    assert channel.sent[-1] == ("C123:two", "sibling-answer")
    release.set()
    await _wait_for_sent_count(channel, 4)
    assert channel.sent[-1] == ("C123:one", "talon-sensitive-answer")
    assert "before-question" not in str(inputs[-1])
    await send("/privacy on")
    await send("talon-sensitive-followup")
    assert "talon-sensitive-question" in str(inputs[-1])
    assert "talon-sensitive-answer" in str(inputs[-1])
    await send("/privacy off")
    await send("after-question")
    assert channel.sent[-1] == ("C123:one", "after-answer")
    assert "talon-sensitive-" not in str(inputs[-1])


@pytest.mark.parametrize("name", ["task", "create_job", "manage_goal"])
async def test_private_mode_declines_durable_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    model = ToolModel(responses=[call(name, description="sensitive"), AIMessage(content="done")])
    async with private_runtime(tmp_path, monkeypatch, model) as runtime:
        result = await runtime.invoke(AgentRequest("chat", "sensitive", private=True))
        assert "unavailable in privacy mode" in result.text


async def test_private_turn_skips_configured_model_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Cache(InMemoryCache):
        async def alookup(self, prompt: str, llm_string: str) -> None:
            del llm_string
            assert "private-input" not in prompt

    model = _RecordingToolModel(responses=["ok"], cache=Cache())
    async with private_runtime(tmp_path, monkeypatch, model) as runtime:
        result = await runtime.invoke(AgentRequest("chat", "private-input", private=True))
        assert result.text == "ok"


async def test_private_mode_never_bypasses_custom_middleware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _RecordingToolModel(responses=["bypassed middleware"])
    async with private_runtime(
        tmp_path, monkeypatch, model, middleware=(AgentMiddleware(),)
    ) as runtime:
        result = await runtime.invoke(AgentRequest("chat", "sensitive", private=True))
        assert "middleware" in result.text
        assert not model.seen


async def test_ambient_sdk_tracing_is_reported_and_disabled_for_private_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING_V2", "true")
    langsmith_utils.get_env_var.cache_clear()
    model = ToolModel(responses=[AIMessage(content="noted")])
    client = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
    config = _config(tmp_path, {"DEEPAGENTS_TALON_CONTEXT_SIZE": "30000"})
    runtime = DeepAgentRuntime(model="test:model", assistant_dir=tmp_path, env=config.env)
    chat = Chat()
    host = TalonHost(config=config, agent=runtime, channels=[chat])

    async def converse() -> None:
        await host.start()
        try:
            assert "Tracing is on" in await chat.ask("/privacy")
            await chat.ask("normal-question")
            assert "Tracing is off" in await chat.ask("/privacy on")
            await chat.ask("sensitive-question")
        finally:
            await host.stop()

    await asyncio.create_task(converse(), context=Context())
    await asyncio.to_thread(wait_for_all_tracers)
    assert "normal-question" in str(client.method_calls)
    assert "sensitive-question" not in str(client.method_calls)


async def test_failed_exit_keeps_memory_only_followup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _RecordingToolModel(responses=["private-answer", "follow-up"])
    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
    config = _config(tmp_path, {"DEEPAGENTS_TALON_CONTEXT_SIZE": "30000"})
    runtime = DeepAgentRuntime(model="test:model", assistant_dir=tmp_path, env=config.env)
    chat = Chat()
    host = TalonHost(config=config, agent=runtime, channels=[chat])
    await host.start()
    try:
        await chat.ask("/privacy on")
        await chat.ask("private-input")
        path = config.conversation_state_path
        path.rename(path.with_suffix(".bak"))
        path.mkdir()
        assert "Could not" in await chat.ask("/privacy off")
        await chat.ask("continue")
        assert "private-input" in str(model.seen[-1])
        assert "private-answer" in str(model.seen[-1])
    finally:
        await host.stop()


async def test_overflow_recommends_private_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FullModel(ToolModel):
        async def agenerate(self, *_args: object, **_kwargs: object) -> LLMResult:
            msg = "private-input"
            raise ContextOverflowError(msg)

    async with private_runtime(tmp_path, monkeypatch, FullModel(responses=[])) as runtime:
        result = await runtime.invoke(AgentRequest("chat", "private-input", private=True))
        assert "/new" in result.text
        assert "privacy" in result.text
        assert "private-input" not in result.text
