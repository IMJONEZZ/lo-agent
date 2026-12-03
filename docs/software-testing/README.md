# Software Testing (INFR10057) — Coursework Evidence

This folder holds the evidence for the University of Edinburgh *Software Testing*
course portfolio (semester 1, 2026–7). The software under test is **lo-agent**
(itself), and all evidence for the five learning outcomes lives in this
repository.

> Per the course's option to use a repository other than University GitLab
> ("unless you definitely want to use something different"), this public GitHub
> project serves as both the software and the evidence repository; auditors can
> read everything here without access grants.

## Index

| LO | Learning outcome | Evidence in this repo | Status |
|----|------------------|-----------------------|--------|
| 1 | Requirements | [`LO1-requirements.md`](LO1-requirements.md) — requirements structured by type (incl. security), levels & sub-system integration, test approaches labelled validation/verification, limitations | ✅ |
| 2 | Test planning & instrumentation | [`LO2-test-plan.md`](LO2-test-plan.md): the test plan: requirement priorities, scaffolding & instrumentation, lifecycle & risks, evaluation of the plan and of the instrumentation | ✅ |
| 3 | Testing techniques, coverage & yield | [`LO3-test-log.md`](LO3-test-log.md): the test log: composability DAGs, planted faults, branch coverage and mutation testing, with results in [`LO3-evidence/`](LO3-evidence/) | ✅ |
| 4 | Limitations, evaluation & statistics | [`LO4-evaluation.md`](LO4-evaluation.md): gaps, targets, how the testing compares, and what it would take, with the mutation and planted-fault runs in [`LO4-evidence/`](LO4-evidence/) | ✅ |
| 5 | Reviews, inspections & CI/automation | [`LO5-review-and-ci.md`](LO5-review-and-ci.md): the code review, the CI pipeline ([`tests.yml`](../../.github/workflows/tests.yml)), the testing in it, and what it catches | ✅ |

Each file is a living document updated as the corresponding work progresses.
