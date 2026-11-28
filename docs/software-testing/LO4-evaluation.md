# LO4 — Evaluation of the testing (lo-agent)

LO 4: "Evaluate the limitations of a given testing process, using statistical methods where
appropriate, and summarise outcomes."

## Gaps and omissions (criterion 4.1)

The testing so far has several issues between the LO2 plan and the LO3 results.

The format here is: Problem, Why it's a problem (context), and Solution

- No real-model runs have happened yet because of compute and time. The DAGs, replay, and the
  harness comparison have only run on the mock.
  - The LO2 rule for composability says every DAG should pass on the real model, and the mock
    doesn't give us any idea whether an output is good. Replay on real hardware and the
    comparison haven't been tested at all.
  - So we're going to run the real-model DAGs (a representative sample) on a GLM5.3-Flash model
    that I'm running out of my flat, and `lo replay` now and again before each release.
- There's currently no operational profile (data). lo doesn't collect telemetry, so there's no
  record beyond what users say for how people actually use it.
  - Reliability can only be estimated from a valid statistical sample of real use, so we can't
    claim a failure rate. It's also why longer runs don't have a stopping rule yet.
  - So we'll make a profile from dogfooding and opted-in users' `lo export --full` transcripts,
    and meanwhile use bug-report history (Github and Discord issues) as a process-based measure.
- We have low coverage outside of the core functionality. The TUI and the CLI are the least
  covered and the J-Lens and native tests were skipped because their packages aren't installed on
  this hardware.
  - These are effectively untested areas
  - I'll add some tests
- The mock ignores wording. A bunch of the mutations only change text sent to the model
  - Prompt and tool description changes can change what a real model does (prompting changes
    behavior)
  - We'll score some real model runs on a fixed task set to catch prompt changes
- We need to plant some more faults
  - With 5 of 5 caught, the most that can be said with 95% confidence is that the DAGs catch at
    least 55% of faults like these. The 77.1% mutation score only describes `agent/goal.py`.
  - Plant more faults, for example by running mutation testing on the modules the DAGs exercise
    (`agent/loop.py`, `guardrails/`), sampling mutants if the full set is too slow.
- I am the only tester
  - Developer as tester has blind spots
  - I'm treating user bug reports as independent check, but this isn't really fixable rn
- We don't have an actual CI pipeline
  - A change can be pushed without any tests running
  - Gotta get that default suite CI up

## Target levels (criterion 4.2)

Here are the targets for testing. Same format: test, target, why

- Composability DAGs on the mock
  - All 12 combinations pass on every push
  - The mock is deterministic and we're testing every combination, so anything under perfect is a
    regression
- Composability DAGs on the real model
  - Each of the 12 combinations runs 5 times, 60 runs in all, and all 60 pass
  - A real model's output varies, so one pass per combination doesn't show it will keep working.
    With no failures in 60 runs, the failure rate is under 5% with 95% confidence (3/60 = 0.05),
    and every combination is still covered
- Determinism and replay
  - Every recorded session replays on the mock and on our supported setups (just this setup for
    right now)
  - determinism and replay mean byte-level here, so any mismatch is a failure
- Comparison with the other harnesses
  - About 80 runs per harness on the same tasks
  - That's how many it takes to tell a 20-point difference in success rate, such as 60% against
    80%, from chance 4 times out of 5 at the usual 5% significance level. A 15-point difference
    would need about 150
- Branch coverage
  - 85% of branches in the core (`agent`, `events`, `server`, `guardrails`), 70% of statements in
    the TUI and the CLI, and the J-Lens and native tests actually run
  - An issue in our core loop will affect everything else, so most of its branches should be tested.
    The TUI and CLI are harder to drive from tests, so we're not aiming as high on coverage there
    for now.
- Mutation score
  - 85% of the non-equivalent mutations caught on the first run, for each module tested
  - The only independent estimate is our first run, so we have to meet the target before writing
    tests for mutations that got through
- Planted faults
  - At least 14 planted faults, all caught
  - That's the fewest that shows the DAGs catch at least 80% of faults like these with 95%
    confidence (0.8^14 is under 0.05)

## How the testing compares with the targets (criterion 4.3)

Here's how the testing compares with the targets. Same format: test, where we are, why

- Composability DAGs on the mock
  - Met: 12 of 12 pass, and since 28 Nov they run on every push
- Composability DAGs on the real model
  - Not met: 0 of 60 runs so far
  - We haven't had the compute time on the home server yet
- Determinism and replay
  - Met on the mock: every DAG run's replay matched on every model call
  - But replay compares the reply text, reasoning and tool calls, not the whole raw response, so
    it isn't byte-level yet. It hasn't run on this setup with a real model either
- Comparison with the other harnesses
  - Not met: no runs yet
  - It's the most expensive target: about 80 runs for each of the 5 harnesses, so around 400 runs
- Branch coverage
  - Close in the core: `events` (95.5%) and `agent` (85.4%) make 85%, `guardrails` (83.7%) and
    `server` (80.1%) don't quite
  - Not close in the TUI (48.5% of statements) or the CLI (55.5%), and the J-Lens and native tests
    still don't run here
- Mutation score
  - Not met: the first run caught 79.3% of the non-equivalent mutations. With 95% confidence the
    real figure is somewhere between 76.6% and 81.7%, so it's under 85% either way
  - The 94.1% at the end doesn't count, because those tests were written after we saw what got
    through
- Planted faults
  - Not met: we planted 5 and caught all 5, against a target of 14
  - 5 of 5 only shows the DAGs catch at least 55% of faults like these

## What it would take to reach the targets (criterion 4.4)

What it would take to reach the targets. Same format: target, what it would take

- Composability DAGs on the real model
  - 60 runs on the GLM5.3-Flash server, tagged so the event log shows each combination got its 5
- Determinism and replay
  - Record sessions on this setup with the real model and replay them. Replay also needs to compare
    the whole raw response, leaving out the fields that change on every call (the response id and
    creation time)
- Comparison with the other harnesses
  - A fixed task set run 80 times in each harness. That's a lot of GPU time, so it may have to start
    with lo against one other harness
- Branch coverage
  - Tests for the missed branches in `server` and `guardrails` (the coverage report lists them),
    journey tests for the parts of the TUI the report shows never run, tests for the CLI commands,
    and a CI job that installs the J-Lens and native packages
- Mutation score
  - First runs on `agent/loop.py` and `guardrails/` before writing any new tests. If a module has
    too many mutations to run, test a random sample of them
- Planted faults
  - 9 more planted faults across the 3 steps of the round, run through `tests/run_dag_faults.py`
