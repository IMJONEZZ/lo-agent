# First mutation runs: `agent/loop.py` and `guardrails/`

mutmut 3.8.1 on 28 Nov 2026. These first runs didn't have tests added before recording the scores.
I used the 16 fast test files and left the DAG and journey tests out because they're too slow to
run once per mutant.

| Module | Mutants | Caught | Got through | No tests | Timed out | Score | 95% interval |
|---|---|---|---|---|---|---|---|
| `agent/loop.py` | 1304 | 791 | 513 | 0 | 0 | 60.7% | 58.0% to 63.3% |
| `guardrails/errors.py` | 18 | 14 | 4 | 0 | 0 | 77.8% | 54.8% to 91.0% |
| `guardrails/guardrails.py` | 127 | 85 | 42 | 0 | 0 | 66.9% | 58.4% to 74.5% |
| `guardrails/loops.py` | 35 | 29 | 6 | 0 | 0 | 82.9% | 67.3% to 91.9% |
| `guardrails/nudges.py` | 46 | 17 | 29 | 0 | 0 | 37.0% | 24.5% to 51.4% |
| `guardrails/rescue.py` | 124 | 93 | 28 | 0 | 3 | 75.0% | 66.7% to 81.8% |
| `guardrails/steps.py` | 82 | 62 | 20 | 0 | 0 | 75.6% | 65.3% to 83.6% |
| `guardrails/validator.py` | 78 | 64 | 14 | 0 | 0 | 82.1% | 72.1% to 89.0% |
| `guardrails/concept_watch.py` | 33 | 0 | 0 | 33 | 0 | 0.0% | - |
| `guardrails/` (all) | 543 | 364 | 143 | 33 | 3 | 67.0% | 63.0% to 70.9% |
| both | 1847 | 1155 | 656 | 33 | 3 | 62.5% | 60.3% to 64.7% |

"No tests" means none of the selected tests runs that code (`concept_watch.py`).

To rerun, replace the `[tool.mutmut]` section of `pyproject.toml` with this one, then run
`uv run --group dev --with mutmut==3.8.1 mutmut run --max-children 4`:

```toml
[tool.mutmut]
source_paths = ["src/"]
only_mutate = ["src/local_harness/agent/loop.py", "src/local_harness/guardrails/*"]
pytest_add_cli_args_test_selection = [
    "tests/test_agent_self_knowledge.py", "tests/test_coordinator.py", "tests/test_goal_server.py",
    "tests/test_guardrails.py", "tests/test_notebook.py", "tests/test_compaction_auto.py",
    "tests/test_agent.py", "tests/test_goal.py", "tests/test_codemode.py", "tests/test_phase2_more.py",
    "tests/test_server.py", "tests/test_polish_followups.py", "tests/test_presets.py",
    "tests/test_self_improvement.py", "tests/test_signals_and_exec.py", "tests/test_toolsearch.py",
]
pytest_add_cli_args = ["-p", "no:cacheprovider"]
use_git_change_detection = false
```
