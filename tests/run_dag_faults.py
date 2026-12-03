"""Plant one fault at a time in a copy of lo's source, and run the composability
DAG suite (tests/test_dag_composability.py) against each.

It measures whether the DAGs find real faults. Each fault is a one-line change
that breaks one item of the LO2 test plan's break list, at one step of the
round. The copy goes ahead of the installed package on PYTHONPATH, so the tests
import the broken code. The repo itself is never changed.

    uv run --group dev python tests/run_dag_faults.py [--out report.md] [FAULT ...]

Not collected by pytest (no test_ prefix). Takes a few minutes per fault.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# name -> (file under src/local_harness, the original text, the faulty text, what it breaks)
FAULTS = {
    "F1-error-not-shown": (
        "tui/render.py",
        "    if ev.type == RUN_FAILED:\n"
        '        return Text(f"  ✗ {p.get(\'error\')}", style="bold " + ROSE)',
        "    if ev.type == RUN_FAILED:\n        return None",
        "the chat no longer shows a failed turn's error (an error the user doesn't see)",
    ),
    "F2-agents-md-dropped": (
        "agent/notebook.py",
        '        if self.repo_dir is None:\n            return ""',
        '        if True:\n            return ""',
        "AGENTS.md never reaches the system prompt (an incorrect output at step 1)",
    ),
    "F3-no-end-event-on-budget": (
        "agent/loop.py",
        '            self.log.append(run_id, RUN_FAILED, {"error": "max_steps exceeded"})\n',
        "",
        "a turn that uses up its step budget logs no end event (not returning to ready)",
    ),
    "F4-tool-result-not-sent-back": (
        "agent/loop.py",
        "                    messages.append(tool_msg)\n                fatal = guardrails.record(",
        "                fatal = guardrails.record(",
        "a tool's result isn't sent back to the model (step 2 → step 3 broken)",
    ),
    "F5-doom-loop-cap-off": (
        "guardrails/loops.py",
        "            if n >= self.hard_cap:",
        "            if n >= self.hard_cap * 100:",
        "the doom-loop guardrail never stops a run (step 3's guardrail stop broken)",
    ),
}


# These are nine more randomly-picked faults on Nov 28, 2026 from the 1847 mutants mutmut made out
# of the agent loop and guardrails. I shuffled them with random seed 20261128 and took the first 9
# who got a line change on a unique line in the file, so it can be checked with a find and replace
# (easy machine-checkable test). If I had picked faults by hand, I'd pick ones I already knew the
# DAGs would catch, maybe without realizing it.
SAMPLED_FAULTS = {
    "F6-execute-tool-name-key": (
        "agent/loop.py",
        '        {"tool_call_id": tc.id, "name": tc.name, "arguments": tc.arguments, "result": result},\n',
        '        {"tool_call_id": tc.id, "XXnameXX": tc.name, "arguments": tc.arguments, "result": result},\n',
        "the tool-call event records the tool's name under the wrong key (mutant xǁAgentǁ_execute_tool__mutmut_36)",
    ),
    "F7-loop-fingerprint-none": (
        "guardrails/loops.py",
        "        fp = self._fingerprint(tc)\n",
        "        fp = self._fingerprint(None)\n",
        "the doom-loop detector fingerprints nothing instead of the call (mutant xǁLoopDetectorǁinspect__mutmut_3)",
    ),
    "F8-prerequisite-nudge-id": (
        "guardrails/steps.py",
        '                    kind="prerequisite",\n                    tool_call_id=tc.id,\n',
        '                    kind="prerequisite",\n                    tool_call_id=None,\n',
        "a prerequisite nudge loses the id of the call it answers (mutant xǁStepEnforcerǁcheck_tools__mutmut_33)",
    ),
    "F9-budget-result-args": (
        "agent/loop.py",
        '        return AgentResult(run_id, "", call_index, "max_steps")\n',
        '        return AgentResult("", call_index, "max_steps")\n',
        "the step-budget stop builds its result with an argument missing (mutant xǁAgentǁ_loop__mutmut_259)",
    ),
    "F10-budget-result-status": (
        "agent/loop.py",
        '        return AgentResult(run_id, "", call_index, "max_steps")\n',
        '        return AgentResult(run_id, "", call_index, "XXmax_stepsXX")\n',
        "the step-budget stop reports the wrong status (mutant xǁAgentǁ_loop__mutmut_264)",
    ),
    "F11-resume-reply-unmatched": (
        "agent/loop.py",
        '                                if tc.id == n.get("tool_call_id")\n',
        '                                if (tc.id == n.get("tool_call_id")) and False\n',
        "on resume, a tool reply is never matched to its call (mutant xǁAgentǁ_reconstruct__mutmut_143)",
    ),
    "F12-resume-pending-pop": (
        "agent/loop.py",
        '            pending.pop(p["tool_call_id"], None)\n',
        "            pending.pop(None)\n",
        "on resume, a tool call is never cleared from the pending list (mutant xǁAgentǁ_reconstruct__mutmut_98)",
    ),
    "F13-guardrail-end-no-error": (
        "agent/loop.py",
        '                self.log.append(run_id, RUN_FAILED, {"error": f"guardrails: {fatal}"})\n',
        "                self.log.append(run_id, RUN_FAILED, None)\n",
        "a guardrail stop logs its end event with no error (mutant xǁAgentǁ_loop__mutmut_228)",
    ),
    "F14-budget-result-count": (
        "agent/loop.py",
        '        return AgentResult(run_id, "", call_index, "max_steps")\n',
        '        return AgentResult(run_id, "", None, "max_steps")\n',
        "the step-budget stop loses its call count (mutant xǁAgentǁ_loop__mutmut_257)",
    ),
}
FAULTS.update(SAMPLED_FAULTS)


def run_fault(name: str, work: Path) -> tuple[int, int, list[tuple[str, str]]]:
    rel, old, new, _ = FAULTS[name]
    copy = work / name
    shutil.copytree(REPO / "src", copy / "src", ignore=shutil.ignore_patterns("__pycache__"))
    target = copy / "src" / "local_harness" / rel
    text = target.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"{name}: the original text isn't in {rel} exactly once; update FAULTS")
    target.write_text(text.replace(old, new))
    xml = copy / "junit.xml"
    env = dict(os.environ, PYTHONPATH=str(copy / "src"))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_dag_composability.py",
            f"--junitxml={xml}",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    cases = [
        c
        for c in ET.parse(xml).getroot().iter("testcase")
        if c.get("name", "").startswith("test_dag[")
    ]
    failed = []
    for case in cases:
        bad = case.find("failure") if case.find("failure") is not None else case.find("error")
        if bad is not None:
            dag = case.get("name").split("[", 1)[1].rstrip("]")
            failed.append((dag, (bad.get("message") or "").splitlines()[0][:200]))
    return len(failed), len(cases), failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "faults", nargs="*", default=list(FAULTS), help="faults to plant (default: all)"
    )
    ap.add_argument("--out", help="write the Markdown results here as well as printing them")
    args = ap.parse_args()
    lines = ["| Fault | What it breaks | DAGs that failed | Which |", "|---|---|---|---|"]
    with tempfile.TemporaryDirectory(prefix="lo-dag-faults-") as tmp:
        for name in args.faults:
            n_failed, total, failed = run_fault(name, Path(tmp))
            which = "<br>".join(f"`{dag}`: {msg}" for dag, msg in failed) or "none"
            lines.append(f"| {name} | {FAULTS[name][3]} | {n_failed} of {total} | {which} |")
            print(f"{name}: {n_failed}/{total} DAGs failed", flush=True)
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        Path(args.out).write_text(report)


if __name__ == "__main__":
    main()
