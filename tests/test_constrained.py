"""generate_constrained: the agent can use lo's grammar features itself (a named
skill, a JSON Schema, or `name ::= body` rules), with lo validating the output."""

from __future__ import annotations

import json

import pytest

from local_harness.agent.codemode import code_mode_access
from local_harness.agent.constrained import (
    CONSTRAINED_TOOL_NAME, constrained_tool, rules_from_text,
)
from local_harness.agent.loop import Agent
from local_harness.agent.permissions import default_permissions
from local_harness.agent.tools import ToolRegistry, builtin_tools
from local_harness.events.log import EventLog
from local_harness.inference.capabilities import Capabilities
from local_harness.inference.client import OpenAICompatClient

from mocks import MockLlamaCpp, chat_response


def _client(reply):
    """A mock server whose every reply is `reply` (or reply(body) if callable)."""
    fn = reply if callable(reply) else (lambda body: chat_response(content=reply))
    return OpenAICompatClient("http://t", "m", transport=MockLlamaCpp(chat_fn=fn).transport())


def test_rules_from_text_reads_gbnf_style_rules():
    rules = rules_from_text('# a comment\nroot ::= "SET " dev " = " num ";"\n'
                            'dev ::= "heater" | "fan"\nnum ::= [0-9]+\n')
    assert rules["dev"] == '"heater" | "fan"'
    assert rules["num"] == "/[0-9]/+"                 # GBNF class -> lo regex atom
    assert rules_from_text('root ::= "[0-9]"')["root"] == '"[0-9]"'   # not inside quotes


def test_rules_from_text_needs_a_root_and_rule_lines():
    with pytest.raises(ValueError, match="root"):
        rules_from_text('cmd ::= "x"')
    with pytest.raises(ValueError, match="name ::= body"):
        rules_from_text("root = x")


async def test_inline_grammar_output_is_returned_when_it_matches():
    tool = constrained_tool(_client("SET heater = 21;"), Capabilities)
    out = await tool.fn(prompt="set the heater to 21",
                        grammar='root ::= "SET " dev " = " num ";"\n'
                                'dev ::= "heater" | "fan"\nnum ::= [0-9]+')
    assert out == "SET heater = 21;"


async def test_output_that_never_matches_is_an_error():
    tool = constrained_tool(_client("turn the heater up"), Capabilities)
    out = await tool.fn(prompt="set the heater to 21", grammar='root ::= "SET heater;"')
    assert out.startswith("error: the text didn't match")


async def test_json_schema_and_named_skill():
    schema = {"type": "object", "properties": {"colour": {"enum": ["red", "teal"]}},
              "required": ["colour"]}
    tool = constrained_tool(_client('{"colour": "teal"}'), Capabilities)
    assert json.loads(await tool.fn(prompt="pick", json_schema=schema)) == {"colour": "teal"}
    assert json.loads(await tool.fn(prompt="pick", json_schema=json.dumps(schema)))["colour"] == "teal"
    yes = constrained_tool(_client("yes"), Capabilities)
    assert await yes.fn(prompt="is 2 > 1?", skill="yes_no") == "yes"


async def test_bad_requests_say_why():
    tool = constrained_tool(_client("x"), Capabilities)
    assert (await tool.fn(prompt="p")).startswith("error: give exactly one")
    assert (await tool.fn(prompt="p", skill="yes_no", grammar='root ::= "a"')).startswith(
        "error: give exactly one")
    assert "couldn't use that constraint" in await tool.fn(prompt="p", skill="no_such_skill")
    assert "couldn't use that constraint" in await tool.fn(prompt="p", grammar="root ::= ((")


def test_the_agent_offers_the_tool_and_it_runs_without_approval():
    tools = ToolRegistry(builtin_tools())
    Agent(_client("x"), tools, EventLog(":memory:"), capabilities=Capabilities(), base_seed=1)
    names = [s["function"]["name"] for s in tools.schemas()]
    assert CONSTRAINED_TOOL_NAME in names
    assert "tools.generate_constrained(" in code_mode_access(tools, None)
    assert "yes_no" in tools.get(CONSTRAINED_TOOL_NAME).description
    assert CONSTRAINED_TOOL_NAME in default_permissions().allow
