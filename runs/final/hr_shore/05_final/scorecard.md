# Scorecard: HRPolicyHelper

| iter | patch | status | dev pass | test pass | grounded (dev) | key-fact recall | citation valid | retrieval hit@k | refusal recall | refusal precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline v0 | - | 75% | 100% | 88% | 96% | 91% | 100% | 88% | 100% |
| 1 | prompt_defect/citation_format | accepted | 79% | 100% | 94% | 96% | 90% | 100% | 88% | 100% |
| 2 | prompt_defect/scope | accepted | 83% | 88% | 88% | 96% | 95% | 100% | 88% | 100% |
| 3 | prompt_defect/citation_rules | rejected: gate | 83% | 88% | 94% | 100% | 91% | 100% | 88% | 100% |

_Sources: `05_baseline/dev/scorecard.json`, `04_iterations/iter_N/dev/scorecard.json`, `05_baseline/sealed/**/test_scorecard.json`, `04_iterations/summary.json`. Rejected iterations show the CANDIDATE's scores; they were reverted and not shipped._

## Shipped agent, dev, by question type

| type | pass |
|---|---|
| ambiguous | 1/1 (100%, 95% CI 21-100%) |
| answerable | 9/11 (82%, 95% CI 52-95%) |
| multidoc | 3/4 (75%, 95% CI 30-95%) |
| out_of_scope | 7/8 (88%, 95% CI 53-98%) |

## Shipped agent, test, by question type

| type | pass |
|---|---|
| answerable | 5/5 (100%, 95% CI 57-100%) |
| multidoc | 1/2 (50%, 95% CI 10-90%) |
| out_of_scope | 1/1 (100%, 95% CI 21-100%) |
