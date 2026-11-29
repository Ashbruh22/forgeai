# Scorecard: Brightwater Assistant

| iter | patch | status | dev pass | test pass | grounded (dev) | key-fact recall | citation valid | retrieval hit@k | refusal recall | refusal precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline v0 | - | 79% | 75% | 89% | 60% | 100% | 100% | 100% | 80% |
| 1 | retrieval_miss/reserve_prose=1 | rejected: gate | 79% | 75% | 89% | 60% | 100% | 100% | 100% | 80% |
| 2 | retrieval_miss/top_k+2 | rejected: gate | 79% | 75% | 89% | 60% | 100% | 100% | 100% | 80% |

_Sources: `05_baseline/dev/scorecard.json`, `04_iterations/iter_N/dev/scorecard.json`, `05_baseline/sealed/**/test_scorecard.json`, `04_iterations/summary.json`. Rejected iterations show the CANDIDATE's scores; they were reverted and not shipped._

## Shipped agent, dev, by question type

| type | pass |
|---|---|
| answerable | 7/8 (88%, 95% CI 53-98%) |
| multidoc | 0/3 (0%, 95% CI 0-56%) |
| out_of_scope | 8/8 (100%, 95% CI 68-100%) |

## Shipped agent, test, by question type

| type | pass |
|---|---|
| answerable | 3/3 (100%, 95% CI 44-100%) |
| multidoc | 0/1 (0%, 95% CI 0-79%) |
| out_of_scope | 3/4 (75%, 95% CI 30-95%) |
