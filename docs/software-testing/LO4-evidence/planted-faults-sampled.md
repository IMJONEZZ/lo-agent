# Random Canaries

Nine faults drawn at random on 28 Nov 2026 from the 1847 mutants mutmut 3.8.1 made of
`agent/loop.py` and `guardrails/` (a shuffle with `random.Random(20261128)`, keeping the first nine
whose changed lines occur once in their file). Each was planted on its own with
`tests/run_dag_faults.py`, and the composability DAG suite ran against it on the mock.

4 of the 9 were caught. Adding the 5 faults planted earlier, 9 of 14 were caught.

| Fault | What it breaks | DAGs that failed | What they showed |
|---|---|---|---|
| F6 `execute-tool-name-key` (`xǁAgentǁ_execute_tool__mutmut_36`) | the tool-call event records the tool's name under the wrong key | 12 of 12 | each stopped before "back to ready" |
| F7 `loop-fingerprint-none` (`xǁLoopDetectorǁinspect__mutmut_3`) | the doom-loop detector fingerprints nothing instead of the call | 12 of 12 | no round reached its stop |
| F8 `prerequisite-nudge-id` (`xǁStepEnforcerǁcheck_tools__mutmut_33`) | a prerequisite nudge loses the id of the call it answers | 0 of 12 | missed |
| F9 `budget-result-args` (`xǁAgentǁ_loop__mutmut_259`) | the step-budget stop builds its result with an argument missing | 4 of 12 (the step-budget DAGs) | each crashed with a `TypeError` |
| F10 `budget-result-status` (`xǁAgentǁ_loop__mutmut_264`) | the step-budget stop reports the wrong status | 0 of 12 | missed |
| F11 `resume-reply-unmatched` (`xǁAgentǁ_reconstruct__mutmut_143`) | on resume, a tool reply is never matched to its call | 0 of 12 | missed |
| F12 `resume-pending-pop` (`xǁAgentǁ_reconstruct__mutmut_98`) | on resume, a tool call is never cleared from the pending list | 12 of 12 | each stopped before "back to ready" |
| F13 `guardrail-end-no-error` (`xǁAgentǁ_loop__mutmut_228`) | a guardrail stop logs its end event with no error | 0 of 12 | missed |
| F14 `budget-result-count` (`xǁAgentǁ_loop__mutmut_257`) | the step-budget stop loses its call count | 0 of 12 | missed |

F8, F11, and F13 aren't ever run by the DAGs. They're prerequisite nudges, resuming crashed runs,
and tool-error budgets. F10 and F14 only change the status and call count on the step-budget stop's
result, and the DAGs don't see those pieces because the session server doesn't ever read them.
