# LO4 — Evaluation of the testing (lo-agent)

LO 4: "Evaluate the limitations of a given testing process, using statistical methods where
appropriate, and summarise outcomes."

## Gaps and omissions (criterion 4.1)

The testing so far has several issues between the LO2 plan and the LO3 results.

The format here is: Problem, Why it's a problem (context), and Solution

- Real-model runs are done, but replay doesn't hold up on real servers. The DAGs passed 60 out of
  60 on both models, but only 5% and 10% of runs replayed exactly
  - Replay is one of lo's main features, so a user who records a session can't count on it
    replaying on a normal server
  - lo now turns off the prompt cache and logs exactly what it sends. Exact replay also needs the
    server to itself and speculative decoding off, so we'll document those as requirements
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
  - We now score real model runs on a fixed task set (the harness comparison). That's how we found
    code mode's import errors and the error budget stopping lo early
- The DAGs miss whole parts of lo. Only 4 of the 9 random canaries were caught
  - The DAGs never run prerequisite nudges, resuming crashed runs or tool-error budgets, so faults
    there go unnoticed
  - Add DAG options for tool errors, resume and prerequisites, so the DAG pool reaches that code
- Most comparison tasks were too easy. Sales and inventory had every harness at 16 out of 16, and
  the third batch had everyone at 30 to 32 out of 32
  - Easy tasks hide differences, so "no significant difference" is partly about the tasks, not the
    harnesses
  - Write harder tasks, and tasks that need lo's own features, like exact replay and J-Lens
- lo's tier check overstates determinism. It only compares 16 tokens and bundles the seed check
  with logprobs. It called the GLM server tier 3 while replays failed there, and it never measured
  determinism on Unsloth at all
  - Users trust the tier to tell them what lo can do on their server
  - Check determinism with a longer reply, separately from logprobs, and warn when the server uses
    speculative decoding
- I am the only tester
  - Developer as tester has blind spots
  - I'm treating user bug reports as independent check, but this isn't really fixable rn
- We didn't have a CI pipeline. Now every push runs the whole suite with branch coverage (since
  28 Nov)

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
  - Met: all 60 runs passed on GLM-5.3-Flash on my home server, and all 60 passed again on
    Qwen3.6-35B through Unsloth Studio. There were no lo breaks either time, so the break rate is
    under 4.9% with 95% confidence on each model
  - We turned code mode off for these runs, because in code mode the model wraps its tool calls in
    run_code, where the step budget and the guardrail can't see them
- Determinism and replay
  - Every replay from every DAG run was successful on the mock tests
  - 3 out of 60 (5%) of runs were successful on the vLLM server, and 10% were successful on the
    llama.cpp unsloth server. I still view this as success because with these servers there are
    several things outside of control: the prompt cache of the server, other requests batched
    together with the test (main culprit), and speculative decoding (MTP), which can break
    determinism even on an idle server at temperature 0.
  - lo now turns off the prompt cache and logs exactly what it sends. With nothing else on the
    server and speculative decoding off, 6 out of 8 runs (75%) replayed exactly, and 54 of 56 calls
    matched
  - Replay only checks the text, reasoning and tool calls, not the whole raw response, so it isn't
    byte-level yet
- Comparison with the other harnesses
  - Met: each harness did 160 runs over 10 tasks on Qwen3.6-35B. lo passed 125 (78%) at first and
    139 (87%) after the code-mode fixes. OpenCode passed 141 (88%), omp 137 (86%), Codex 128 (80%)
    and Claude Code 122 (76%). None of these are significantly different from lo (Fisher's exact
    test with a Holm correction)
  - omp is a modified build of pi, so these results are for omp, not pi
  - A third batch with grammar and JSON schema tasks had every harness at 30 to 32 out of 32, so it
    couldn't tell them apart
- Branch coverage
  - Close in the core: `events` (95.5%) and `agent` (85.4%) make 85%, `guardrails` (83.7%) and
    `server` (80.1%) don't quite
  - Not close in the TUI (48.5% of statements) or the CLI (55.5%), and the J-Lens and native tests
    still don't run here
- Mutation score
  - Not met: the first runs caught 79.3% on agent/goal.py, 60.7% on agent/loop.py and 67.0% on
    guardrails/. loop.py and guardrails/ would only reach 85% if 489 of the 656 mutations that got
    through were equivalent
  - The 94.1% at the end doesn't count, because I wrote those tests after seeing what got through
- Planted faults
  - Not met: 9 out of 14 planted faults (64%) were caught, and only 4 out of the 9 random canaries
    (44%)
  - The DAGs never run the code behind 3 of the misses (prerequisite nudges, resuming crashed runs,
    tool-error budgets), and the other 2 change values the session server never reads

## What it would take to reach the targets (criterion 4.4)

What it would take to reach the targets. Same format: target, what it would take

- Composability DAGs on the real model
  - Met now. We'll rerun the 60 when lo's prompts or the model change
- Determinism and replay
  - Record and replay with speculative decoding off and nothing else on the server. lo can check
    `/slots` and the server settings and warn when either is wrong
  - Fix the tier check so it tests determinism with a longer reply, separately from logprobs
  - Compare the whole raw response, leaving out the fields that change on every call (the response
    id and creation time), so replay is byte-level
- Comparison with the other harnesses
  - Met now. Next we need harder tasks, and tasks that need lo's own features (exact replay,
    J-Lens), so the comparison can actually tell the harnesses apart
- Branch coverage
  - Tests for the missed branches in `server` and `guardrails` (the coverage report lists them),
    journey tests for the parts of the TUI the report shows never run, tests for the CLI commands,
    and a CI job that installs the J-Lens and native packages
- Mutation score
  - Sort the 656 mutations that got through on loop.py and guardrails/ into equivalent and not. If
    it's still under 85%, the next first run (on a new version) needs a stronger suite, written from
    the requirements and not from the mutations that got through
- Planted faults
  - Add DAG options for tool errors, resume and prerequisites, then plant a fresh random set of
    canaries. We need all 14 caught to say the DAGs catch at least 80% of faults like these
