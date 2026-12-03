# LO5 — Review and CI (lo-agent)

LO 5: "Conduct reviews and inspections and design and implement automated testing processes."

## Code review (criterion 5.1)

I reviewed step 3 of composability, lo must give models the ability to stop generating and return
to a ready state, and the per-step budget. LO4 showed that the DAGs don't run all of this code
through the canaries in the prerequisite nudges, resuming crashed runs, and tool-error budgets all
getting through testing. More DAG runs won't create fixes, because they aren't being run during the
DAGs, so I'm reviewing it. I also reviewed the exact replay code because it failed so many times
during the tests.

- What I reviewed, at commit [abe791b](https://github.com/IMJONEZZ/lo-agent/tree/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f):
  - `agent/loop.py`
  - `guardrails/`
  - `inference/capabilities.py` and `inference/adapters/llamacpp.py`
- Criteria: the checklist from the test automation lecture and 2 others of my own
  - Do we have meaningful variable and function names?
  - Have all data errors been considered and tests written for them?
  - Are all exceptions explicitly handled?
  - Are we using types consistently?
  - Is the code linted and formatted?
  - Does every model request get logged properly and counted in the step budget?
  - Is there superfluous code or a comment that's untrue about the code it's referring to?
- How
  - I read the checklist, then read the code. Items 3 and 4 I used a short script
  - Linting and formatting were done with `black` and `ruff` and by my own code standards
  - I wrote this code, so this is a self-review with some acknowledged blind spots

### Findings

Same format as usual: issue (criterion), why it's a problem, fix

1. Compaction's model call skips the step budget and replay (every request through the budget and
   log)
   - `_compact` ([`loop.py` lines 588 to 616](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/loop.py#L588-L616)) calls the model
     directly, not through `_model_call`, so the call isn't counted or logged as a model call.
     Replay only re-sends logged model calls ([`events/replay.py` line 20](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/events/replay.py#L20))
   - Count it and log it like any other model call, so replay re-sends it
2. `max_steps` doesn't count what its comment says (names)
   - The comment ([`loop.py` line 265](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/loop.py#L265)) says "model calls per
     turn", but with a step policy one step can make `max_retries + 1` calls, and on a
     tool-calling turn each call sends two requests ([lines 632 to 656](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/loop.py#L632-L656)
     and [696 to 705](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/loop.py#L696-L705)). Only one is counted. The TUI turns the policy
     on at high effort, where one step can send up to 4 requests
   - Count every request, or call it steps per turn
3. The doom-loop check can stop a model that's doing different work (data errors)
   - It only compares the tool name and the first 200 characters of the arguments
     ([`guardrails/loops.py` lines 26 to 27](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/guardrails/loops.py#L26-L27)). In my check, six
     different writes to a long file that only differed after character 200 got a nudge on the
     3rd and were stopped on the 6th
   - Compare a hash of the whole arguments
4. The doom-loop check misses the same call with its keys in a different order (data errors)
   - The same write six times, with its JSON keys swapping order, got two nudges and was never
     stopped
   - Sort the keys before comparing
5. Resume ignores compaction (data errors)
   - `_reconstruct` ([`loop.py` line 780](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/loop.py#L780)) rebuilds a crashed run
     from its logged calls but skips the compaction event, so a resumed run gets its whole history
     back and compacts again with a new summary ([lines 486 to 488](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/loop.py#L486-L488)).
     It carries on from a different context than the one it crashed with. No test resumes a
     compacted run
   - Rebuild from the logged summary, and add that test
6. The tier check says nothing reliable about determinism (data errors)
   - It tests seeds and logprobs in the same requests
     ([`inference/capabilities.py` lines 212 to 223](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/inference/capabilities.py#L212-L223)), so
     when Unsloth rejected logprobs the seed check failed too, and it got tier 0. The seed check
     only compares 16 tokens from two back-to-back requests, so GLM got tier 3 while only 5% of its
     runs replayed
   - Check seeds on their own, with a longer reply (LO4, 4.4)
7. Unsloth Studio is labelled as LM Studio (names)
   - Any llama.cpp server that serves `/v1/responses` gets relabelled "lmstudio"
     ([`capabilities.py` lines 253 to 258](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/inference/capabilities.py#L253-L258)). Replay isn't
     affected, since both get the same request
   - Identify LM Studio by something only it sends
8. Dead code (code that never runs)
   - The llama.cpp adapter's `prepare_body`
     ([`inference/adapters/llamacpp.py` lines 51 to 56](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/inference/adapters/llamacpp.py#L51-L56))
     is never called, and its comment says to reuse the prompt cache, the opposite of what exact
     replay does now. `Round.start_seq` and `Goal.set_seq`
     ([`agent/goal.py` lines 97](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/goal.py#L97) and [117](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/goal.py#L117))
     are written but never read, which mutation testing found in LO3 (issue 8 in the test log)
   - Delete them
9. The budgets count two different ways (types used consistently)
   - The error budgets stop when a count goes over its max
     ([`guardrails/errors.py` lines 33 to 48](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/guardrails/errors.py#L33-L48)), and the doom-loop
     check stops when a count reaches its cap ([`loops.py` line 41](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/guardrails/loops.py#L41)).
     The names don't say which
   - Pick one way, or name them so it's clear
10. No formatting rule (formatting)
    - Nothing in the repo or CI says how code should be formatted. The code mostly stays under 100
      characters, but ruff at 100 would still reformat 6 of the 7 files, for example the
      misindented lines at [`loop.py` 642 to 644](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/loop.py#L642-L644). `ruff check` found
      one import that isn't at the top of its file ([`loop.py` line 164](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/loop.py#L164))
    - Add `ruff format --check` and `ruff check` to CI (5.2)
- Exceptions: no issues. `_loop` logs the failure and re-raises it
  ([`loop.py` lines 574 to 586](https://github.com/IMJONEZZ/lo-agent/blob/abe791b09f957611c2a9ba9e847b9c9fe7aa3a1f/src/local_harness/agent/loop.py#L574-L586)), and it leaves cancellation to the
  session manager on purpose, which logs the end event

### What this review added to testing

- Item 5 is in the resume code now, where canary F11 got through the DAGs
- Items 1 and 2 passed all tests because we don't have a test currently for step budget count
- Items 3 and 4 didn't have tests for inputs
- Items 6 and 7 came from real-model runs

Going to fix all of these

## The CI pipeline (criterion 5.2)

The LO5 sheet only asks for a design, but I already have a pipeline running in lo, so this will
cover what's built and what I'd add to it.

- Current pipeline: [`.github/workflows/tests.yml`](../../.github/workflows/tests.yml) on GitHub
  Actions
  - It runs on every push to main, every PR, and can be invoked
  - Two jobs on Ubuntu, read-only: lint (10-minute timeout), then the tests (30-minute timeout),
    which only start if lint passes
  - Lint steps:
    - check out the code
    - install uv
    - `ruff check` and `ruff format --check` (ruff 0.6.9, pinned in the lock file)
  - Test steps:
    - check out the code
    - install uv
    - install lo, including the dev dependencies (`--locked`, so CI fails if there's a
      disagreement between `pyproject.toml` and the .lock file)
    - run the whole suite with branch coverage
    - return the coverage report (fails under 59%) and the DAG results table
  - To get lint passing, I formatted the code with ruff (151 files) and fixed the 5 lint errors
    left after ruff's automatic fixes (review finding 10)
- What I'd add to it:
  - make the tests a required check on main, so a failed run blocks a merge
  - a weekly run of a random sample of mutants because mutation testing is too slow for every push
  - the real-model DAGs and replay before each release, on a self-hosted runner with a GPU (this is
    impossible right now because GitHub's free runners have no GPU and I'm not dedicating one of my
    research servers to this).
  - A job that installs the J-Lens packages so the tests stop being skipped (also impossible, the
    packages require a GPU)
- How I'd build it: more jobs in the same workflow file. The mutation job runs on a schedule, and
  the real-model job runs by hand or on a release tag

## Testing in the pipeline (criterion 5.3)

- On every push (takes about 6.5 minutes):
  - unit tests
  - journey tests with the mock model
  - the 12 composability DAGs
  - branch coverage over the published package
- [The latest run](https://github.com/IMJONEZZ/lo-agent/actions/runs/47010761419): 623 passed, 8
  skipped, 9 deselected, 59.2% coverage. [The LO3 run](LO3-evidence/coverage.md) got 58.9%
- Test requirements:
  - Fast enough to run on every push
  - deterministic
- What we're not doing rn:
  - 8 skipped: the 7 J-Lens tests and the native test because CI doesn't install numpy or torch
  - 9 deselected: the pseudo-terminal tests and live model tests, which need a real terminal and a
    real model respectively
  - the real model DAGs and replay: need a GPU and a real model
  - Mutation testing: too slow to happen on every push
  - harness comparison: waaaay too slow, takes hours on GPUs
- Level of testing for each stage:
  - every push: everything above + the linting
  - weekly: mutation test sample
  - before release: real model DAGs and replay

TODO: not all review findings have tests.

## Validating the pipeline (criterion 5.4)

- [Every run so far has passed](https://github.com/IMJONEZZ/lo-agent/actions/workflows/tests.yml)
- Some of the CI tests are the same tests that catch our
  [canaries (planted faults)](LO4-evidence/planted-faults-sampled.md)
- Here's what I know it catches:
  - Broken composability because that DAG would show broken in the CI output
  - Broken replay would show broken in the CI output
  - Unit-level regression also shows in CI output
  - Dependency changes not in the lock file would fail at the install step
  - Linting and formatting problems would fail in the lint job
  - a drop in coverage would fail in the coverage report
- What this wouldn't catch:
  - Anything that needs a real model
  - Canaries F8, F11, F13, and F14 (got through the DAGs and unit tests)
  - review findings
