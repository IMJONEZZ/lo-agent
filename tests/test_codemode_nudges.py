"""Code mode's "not available" replies are nudges, not failed blocks: they teach the
tools API, stay out of the tool-error budget (with their own cap), and are logged as
guardrail nudges. Also: csv is importable, datetime.strptime works, and the system
prompt says up front what run_code can use."""

from __future__ import annotations

import json

from local_harness.agent.codemode import (
    RUN_CODE_NAME,
    UNAVAILABLE_PREFIX,
    CodeMode,
    code_mode_access,
    importable_modules,
    run_code_schema,
)
from local_harness.agent.loop import Agent
from local_harness.agent.tools import ToolRegistry, builtin_tools
from local_harness.events.log import GUARDRAIL, RUN_FAILED, EventLog
from local_harness.guardrails.guardrails import Guardrails
from local_harness.inference.capabilities import Capabilities
from local_harness.inference.client import OpenAICompatClient

from mocks import MockLlamaCpp, chat_response


def _reg():
    return ToolRegistry(builtin_tools())


async def test_blocked_builtins_nudge_and_point_at_the_tools():
    cm = CodeMode(_reg())
    for code, hint in (
        ("return open('a.txt').read()", "tools.read_file"),
        ("exec('x = 1')\nreturn 1", "tools.bash"),
        ("return eval('1 + 1')", "tools.calculator"),
        ("return compile('1', 'f', 'eval')", "tools.bash"),
    ):
        out = await cm.run(code)
        assert out.startswith(UNAVAILABLE_PREFIX), code
        assert hint in out, code
        assert "codemode.py" not in out


async def test_csv_is_importable():
    out = await CodeMode(_reg()).run(
        "import csv\nrows = list(csv.reader(['a,b', '1,2']))\nreturn rows[1]"
    )
    assert '"1"' in out and '"2"' in out and not out.startswith(UNAVAILABLE_PREFIX)


async def test_strptime_works_in_code_mode():
    out = await CodeMode(_reg()).run(
        "import datetime\nreturn datetime.datetime.strptime('2026-03-09', '%Y-%m-%d').day"
    )
    assert "9" in out and not out.startswith(("error:", UNAVAILABLE_PREFIX))


def test_importable_list_is_generated_and_complete():
    mods = importable_modules()
    assert "csv" in mods and "json" in mods and "_strptime" not in mods
    desc = run_code_schema("  tools.x()")["function"]["description"]
    for mod in mods:
        assert mod in desc
    assert "_strptime" not in desc


def test_access_block_lists_tools_and_modules():
    reg = _reg()
    text = code_mode_access(reg, None)
    assert "tools.read_file" in text and "tools.bash" in text
    assert "csv" in text and "_strptime" not in text
    assert "os, sys, pathlib, glob" in text


def test_nudged_batch_neither_counts_nor_resets_the_error_budget():
    g = Guardrails(["run_code"])
    assert g.record(["run_code"], True) is None  # 1 failing batch
    assert g.record(["run_code"], False, nudged=True) is None
    assert g.errors.consecutive_tool_errors == 1  # not reset by the nudge
    assert g.record(["run_code"], True) is None  # 2
    assert g.record(["run_code"], True) is not None  # 3 -> fatal, as before


def test_nudges_have_their_own_cap():
    g = Guardrails(["run_code"], max_unavailable=5)
    for _ in range(5):
        assert g.record(["run_code"], False, nudged=True) is None
    reason = g.record(["run_code"], False, nudged=True)  # the 6th in a row
    assert reason and "code-mode nudges exhausted" in reason
    assert g.errors.consecutive_tool_errors == 0


def test_a_clean_batch_resets_the_nudge_count():
    g = Guardrails(["run_code"], max_unavailable=1)
    assert g.record(["run_code"], False, nudged=True) is None
    assert g.record(["run_code"], False) is None
    assert g.record(["run_code"], False, nudged=True) is None


async def test_loop_survives_repeated_blocked_imports():
    # Four blocks in a row that each import something code mode doesn't have (different
    # each time, as real models do, so the doom-loop guard stays out of it): the old
    # budget ended the run at the third.
    works = json.dumps({"code": 'return await tools.calculator(expression="6*7")'})
    script = {
        i: chat_response(
            tool_calls=[(f"c{i}", RUN_CODE_NAME, json.dumps({"code": f"import {mod}\nreturn 1"}))]
        )
        for i, mod in enumerate(["os", "glob", "sys", "pathlib"], start=1)
    }
    script[5] = chat_response(tool_calls=[("c5", RUN_CODE_NAME, works)])
    script[6] = chat_response(content="It is 42.")
    tools = _reg()
    names = [s["function"]["name"] for s in tools.schemas()] + [RUN_CODE_NAME]
    client = OpenAICompatClient("http://t", "m", transport=MockLlamaCpp(script=script).transport())
    log = EventLog(":memory:")
    agent = Agent(
        client,
        tools,
        log,
        capabilities=Capabilities(),
        base_seed=1,
        max_steps=10,
        code_mode=True,
        guardrails_factory=lambda: Guardrails(names),
    )
    result = await agent.run("compute 6*7")
    assert result.status == "completed" and "42" in result.answer
    nudges = [
        e.payload
        for e in log.events(result.run_id, type=GUARDRAIL)
        if e.payload.get("kind") == "code_mode_unavailable"
    ]
    assert len(nudges) == 4 and "import 'os'" in nudges[0]["reason"]
    assert not log.events(result.run_id, type=RUN_FAILED)


async def test_system_prompt_says_what_code_mode_has():
    client = OpenAICompatClient("http://t", "m", transport=MockLlamaCpp(script={}).transport())
    agent = Agent(
        client,
        _reg(),
        EventLog(":memory:"),
        capabilities=Capabilities(),
        base_seed=1,
        code_mode=True,
    )
    text = agent._system_message("task").content
    assert "What you have access to inside run_code" in text
    assert "tools.read_file" in text and "csv" in text
