"""generate_constrained: the agent's own route to lo's grammar features.

The agent calls it (directly, or as `tools.generate_constrained` in code mode) when
some text must follow a format exactly. The constraint is one of:

- a named grammar skill (sql_select, yes_no, json_extract, or one from the user's
  skills folder),
- a JSON Schema,
- a grammar written as `name ::= body` rules (GBNF-style, which models know).

The model then writes that text with the constraint applied on the server where the
server supports it (grammar-constrained decoding), and lo validates the text either
way (validate-and-retry on servers without grammars), through the same path as
`lo skill`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .tools import Tool

CONSTRAINED_TOOL_NAME = "generate_constrained"

_DESCRIPTION = (
    "Have the model write text that is guaranteed to follow a format. Give `prompt` "
    "(what to write) and exactly one of: `skill` (a named grammar: {skills}), "
    "`json_schema` (a JSON Schema the output must match), or `grammar` (rules, one per "
    'line, as `name ::= body`, with a rule called `root`; bodies use "literals", rule '
    "names, [character classes], ( ), |, ?, * and +). Use it whenever text you write "
    "must match a format exactly: a command in a given grammar, JSON that must fit a "
    "schema, a single read-only SQL SELECT. Returns the text."
)

# a GBNF character class outside quotes, e.g. [0-9] or [a-z_]
_CHAR_CLASS = re.compile(r'"(?:[^"\\]|\\.)*"|/(?:[^/\\]|\\.)*/|\[(?:[^\]\\]|\\.)*\]')


def _classes_to_regex(body: str) -> str:
    """lo's grammar syntax writes character classes as /[0-9]/; accept GBNF's bare [0-9]."""

    def swap(m: re.Match) -> str:
        tok = m.group(0)
        return f"/{tok}/" if tok.startswith("[") else tok

    return _CHAR_CLASS.sub(swap, body)


def rules_from_text(text: str) -> dict[str, str]:
    """Parse `name ::= body` lines (blank lines and # comments skipped)."""
    rules: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "::=" not in line:
            raise ValueError(f"not a rule (expected `name ::= body`): {line!r}")
        name, body = line.split("::=", 1)
        rules[name.strip()] = _classes_to_regex(body.strip())
    if "root" not in rules:
        raise ValueError("the grammar needs a rule called `root`")
    return rules


def constrained_tool(client, caps: Callable[[], Any], skills_dir=None, seed: int = 1) -> Tool:
    from ..skills.skill import Skill, SkillRegistry

    registry = SkillRegistry(skills_dir)
    calls = {"n": 0}

    async def generate_constrained(
        prompt: str,
        skill: str = "",
        json_schema: Any = None,
        grammar: str = "",
        max_tokens: int = 1024,
    ) -> str:
        from ..skills.exec import generate_with_skill

        given = [x for x in (skill, json_schema, grammar) if x]
        if len(given) != 1:
            return "error: give exactly one of skill, json_schema or grammar"
        try:
            if skill:
                chosen = registry.get(skill)
            elif json_schema:
                schema = json.loads(json_schema) if isinstance(json_schema, str) else json_schema
                if not isinstance(schema, dict):
                    raise ValueError("json_schema must be a JSON object")
                chosen = Skill(name="inline_schema", json_schema=schema)
            else:
                from ..skills.ir import Grammar

                chosen = Skill(
                    name="inline_grammar",
                    grammar=Grammar.from_rules(rules_from_text(grammar), root="root"),
                )
        except Exception as e:  # noqa: BLE001 — the model sees why, and can fix its input
            return f"error: couldn't use that constraint: {e}"
        calls["n"] += 1
        result = await generate_with_skill(
            client, caps(), chosen, prompt, seed=seed + calls["n"], max_tokens=max_tokens
        )
        if not result.valid:
            return f"error: the text didn't match after {result.attempts} attempts:\n{result.text}"
        return result.text

    names = ", ".join(sorted(registry.names())) or "none installed"
    return Tool(
        name=CONSTRAINED_TOOL_NAME,
        description=_DESCRIPTION.format(skills=names),
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "what the text should say"},
                "skill": {"type": "string", "description": "a named grammar skill"},
                "json_schema": {
                    "type": "object",
                    "description": "a JSON Schema the output must match",
                },
                "grammar": {
                    "type": "string",
                    "description": "rules as `name ::= body` lines, root rule `root`",
                },
                "max_tokens": {"type": "integer", "description": "length limit (default 1024)"},
            },
            "required": ["prompt"],
        },
        fn=generate_constrained,
    )
