# Scorecard: ShipSpareAssistant

| iter | patch | status | dev pass | test pass | grounded (dev) | key-fact recall | citation valid | retrieval hit@k | refusal recall | refusal precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline v0 | - | 60% | 62% | 73% | 69% | 93% | 85% | 86% | 67% |
| 1 | retrieval_miss/top_k+2 | accepted | 75% | 62% | 91% | 69% | 100% | 85% | 100% | 78% |
| 2 | retrieval_miss/query_rewrite | rejected: gate | 65% | 62% | 82% | 69% | 100% | 85% | 86% | 67% |
| 3 | retrieval_miss/top_k+2 | rejected: gate | 75% | 62% | 82% | 69% | 100% | 85% | 100% | 78% |

_Sources: `05_baseline/dev/scorecard.json`, `04_iterations/iter_N/dev/scorecard.json`, `05_baseline/sealed/**/test_scorecard.json`, `04_iterations/summary.json`. Rejected iterations show the CANDIDATE's scores; they were reverted and not shipped._

## Shipped agent, dev, by question type

| type | pass |
|---|---|
| ambiguous | 1/1 (100%, 95% CI 21-100%) |
| answerable | 4/7 (57%, 95% CI 25-84%) |
| multidoc | 1/2 (50%, 95% CI 10-90%) |
| out_of_scope | 7/7 (100%, 95% CI 65-100%) |
| tool_required | 2/3 (67%, 95% CI 21-94%) |

## Shipped agent, test, by question type

| type | pass |
|---|---|
| answerable | 2/3 (67%, 95% CI 21-94%) |
| multidoc | 0/1 (0%, 95% CI 0-79%) |
| out_of_scope | 3/3 (100%, 95% CI 44-100%) |
| tool_required | 0/1 (0%, 95% CI 0-79%) |
