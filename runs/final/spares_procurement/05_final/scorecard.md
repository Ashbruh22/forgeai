# Scorecard: ShipSpareHelper

| iter | patch | status | dev pass | test pass | grounded (dev) | key-fact recall | citation valid | retrieval hit@k | refusal recall | refusal precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline v0 | - | 53% | 56% | 85% | 63% | 92% | 73% | 75% | 50% |
| 1 | retrieval_miss/reserve_prose=1 | accepted | 58% | 56% | 87% | 79% | 96% | 73% | 75% | 75% |
| 2 | retrieval_miss/top_k+2 | accepted | 68% | 67% | 67% | 84% | 100% | 100% | 75% | 75% |
| 3 | retrieval_miss/query_rewrite | rejected: gate | 68% | 78% | 86% | 74% | 100% | 93% | 75% | 60% |

_Sources: `05_baseline/dev/scorecard.json`, `04_iterations/iter_N/dev/scorecard.json`, `05_baseline/sealed/**/test_scorecard.json`, `04_iterations/summary.json`. Rejected iterations show the CANDIDATE's scores; they were reverted and not shipped._

## Shipped agent, dev, by question type

| type | pass |
|---|---|
| ambiguous | 0/1 (0%, 95% CI 0-79%) |
| answerable | 7/8 (88%, 95% CI 53-98%) |
| multidoc | 1/3 (33%, 95% CI 6-79%) |
| out_of_scope | 3/4 (75%, 95% CI 30-95%) |
| tool_required | 2/3 (67%, 95% CI 21-94%) |

## Shipped agent, test, by question type

| type | pass |
|---|---|
| answerable | 3/4 (75%, 95% CI 30-95%) |
| multidoc | 0/2 (0%, 95% CI 0-66%) |
| out_of_scope | 2/2 (100%, 95% CI 34-100%) |
| tool_required | 1/1 (100%, 95% CI 21-100%) |
