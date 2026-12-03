"""Exact replay: on llama.cpp-family servers every recorded call turns the prompt cache
off (so the original and its replay are computed the same way), the log holds the body
that was actually sent, and `lo replay` can tell when the server is busy."""

from __future__ import annotations

import httpx

from local_harness.agent.loop import Agent
from local_harness.agent.tools import ToolRegistry, builtin_tools
from local_harness.events.log import MODEL_CALL, EventLog
from local_harness.events.replay import busy_slots, replay_run
from local_harness.inference.capabilities import Capabilities
from local_harness.inference.client import OpenAICompatClient

from mocks import MockLlamaCpp, chat_response


def _capturing_client(sent: list):
    def fn(body):
        sent.append(body)
        return chat_response(content="done")

    return OpenAICompatClient("http://t", "m", transport=MockLlamaCpp(chat_fn=fn).transport())


async def _run(server: str, **agent_kwargs):
    sent: list = []
    log = EventLog(":memory:")
    agent = Agent(
        _capturing_client(sent),
        ToolRegistry(builtin_tools()),
        log,
        capabilities=Capabilities(server=server),
        base_seed=1,
        **agent_kwargs,
    )
    result = await agent.run("say done")
    logged = [e.payload["request_body"] for e in log.events(result.run_id, type=MODEL_CALL)]
    return sent, logged, log, result.run_id


async def test_llamacpp_calls_turn_the_prompt_cache_off_and_the_log_shows_it():
    for server in ("llama.cpp", "lmstudio"):
        sent, logged, _, _ = await _run(server)
        assert sent[0]["cache_prompt"] is False, server
        assert logged[0]["cache_prompt"] is False, server


async def test_other_servers_get_no_cache_prompt():
    sent, logged, _, _ = await _run("vllm")
    assert "cache_prompt" not in sent[0] and "cache_prompt" not in logged[0]


async def test_replay_resends_the_body_with_the_cache_off():
    _, _, log, rid = await _run("llama.cpp")
    resent: list = []
    report = await replay_run(log, rid, _capturing_client(resent))
    assert resent[0]["cache_prompt"] is False
    assert report.identical


async def test_the_log_holds_the_body_that_was_streamed():
    # A streamed tool turn goes out without logprobs (the least portable combination);
    # the log, and so replay, must hold that body, not the one with logprobs.
    caps = Capabilities(server="llama.cpp", logprobs=True)
    sent: list = []
    log = EventLog(":memory:")
    agent = Agent(
        _capturing_client(sent),
        ToolRegistry(builtin_tools()),
        log,
        capabilities=caps,
        base_seed=1,
        on_token=lambda kind, text: None,
    )
    result = await agent.run("say done")
    logged = [e.payload["request_body"] for e in log.events(result.run_id, type=MODEL_CALL)]
    assert sent[0].get("stream") is True and "logprobs" not in sent[0]
    assert "logprobs" not in logged[0]
    assert {k: v for k, v in sent[0].items() if k not in ("stream", "stream_options")} == logged[0]


async def test_busy_slots_counts_other_requests():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots":
            return httpx.Response(
                200, json=[{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False}]
            )
        return httpx.Response(404)

    client = OpenAICompatClient("http://t", "m", transport=httpx.MockTransport(handler))
    assert await busy_slots(client) == 1
    quiet = OpenAICompatClient(
        "http://t", "m", transport=httpx.MockTransport(lambda r: httpx.Response(404))
    )
    assert await busy_slots(quiet) is None


async def test_a_server_that_rejects_cache_prompt_still_gets_its_turn():
    # lo sends cache_prompt to servers it labels llama.cpp-family (lmstudio included). One that
    # rejects the field must still complete the turn, and the log must hold what was sent.
    sent: list = []

    def fn(body):
        sent.append(body)
        if "cache_prompt" in body:
            return httpx.Response(400, json={"error": {"message": "unknown field cache_prompt"}})
        return chat_response(content="done")

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        if request.url.path == "/v1/chat/completions":
            out = fn(_json.loads(request.content))
            return out if isinstance(out, httpx.Response) else httpx.Response(200, json=out)
        return httpx.Response(404)

    client = OpenAICompatClient("http://t", "m", transport=httpx.MockTransport(handler))
    log = EventLog(":memory:")
    agent = Agent(
        client,
        ToolRegistry(builtin_tools()),
        log,
        capabilities=Capabilities(server="lmstudio"),
        base_seed=1,
    )
    result = await agent.run("say done")
    assert result.status == "completed"
    assert "cache_prompt" in sent[0] and "cache_prompt" not in sent[-1]
    logged = [e.payload["request_body"] for e in log.events(result.run_id, type=MODEL_CALL)]
    assert "cache_prompt" not in logged[0]
