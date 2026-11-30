# ShipSpareHelper: build report

- Brief: "Our technical superintendents need help finding ship spares, comparing suppliers, estimating order cost with discounts, and knowing when parts will arrive. It should also tell them what's in stock right now at each port."
- Purpose: Help technical superintendents find ship spares, compare suppliers, estimate costs, and track inventory.
- Models (`manifest.json`): {'agent': {'name': 'qwen3:8b', 'temperature': 0.1, 'seed': 7, 'digest': '500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41', 'num_ctx': 6144}, 'judge': {'name': 'llama3.1:8b', 'temperature': 0.0, 'seed': 7, 'digest': '46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e', 'num_ctx': 4096}}
- Eval set sha256: `e4bae78b711c8b4c...`; judge fingerprint: `75630c97db01b2b7...` (both frozen before scoring; a change stops the run)

## 1. Headline

**Shipped agent:** the agent after iteration 2 (the last accepted patch), `05_final/agent.yaml`.

|  | dev (the optimizer saw it) | test (sealed from the optimizer) |
|---|---|---|
| baseline v0 | 10/19 (53%, 95% CI 32-73%) | 5/9 (56%, 95% CI 27-81%) |
| shipped agent | 13/19 (68%, 95% CI 46-85%) | 6/9 (67%, 95% CI 35-88%) |

_Sources: `05_baseline/dev/scorecard.json`, `05_baseline/sealed/test_scorecard.json`, `04_iterations/iter_2/dev/scorecard.json`, `05_baseline/sealed/iter_2/test_scorecard.json`._

**Read these with the intervals:** the test split has 9 cases, so one case moves the test score by 11 points and the 95% intervals are wide. A difference smaller than the interval is not evidence of a change.


## 2. Per-iteration scorecard

| iter | patch | status | dev pass | test pass | grounded (dev) | key-fact recall | citation valid | retrieval hit@k | refusal recall | refusal precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline v0 | - | 53% | 56% | 85% | 63% | 92% | 73% | 75% | 50% |
| 1 | retrieval_miss/reserve_prose=1 | accepted | 58% | 56% | 87% | 79% | 96% | 73% | 75% | 75% |
| 2 | retrieval_miss/top_k+2 | accepted | 68% | 67% | 67% | 84% | 100% | 100% | 75% | 75% |
| 3 | retrieval_miss/query_rewrite | rejected: gate | 68% | 78% | 86% | 74% | 100% | 93% | 75% | 60% |

_Sources: `05_baseline/dev/scorecard.json`, `04_iterations/iter_N/dev/scorecard.json`, `05_baseline/sealed/**/test_scorecard.json`, `04_iterations/summary.json`. Rejected iterations show the CANDIDATE's scores; they were reverted and not shipped._


## 3. Failure categories per iteration

**dev**

| category | iter 0 | iter 1 | iter 2 | iter 3 |
|---|---|---|---|---|
| hallucination | 0 | 0 | 1 | 0 |
| wrong_refusal | 1 | 1 | 1 | 1 |
| retrieval_miss | 5 | 4 | 2 | 2 |
| prompt_defect | 3 | 3 | 2 | 3 |
| total failing | 9 | 8 | 6 | 6 |

**test**

| category | iter 0 | iter 1 | iter 2 | iter 3 |
|---|---|---|---|---|
| hallucination | 1 | 1 | 0 | 0 |
| wrong_refusal | 0 | 0 | 0 | 0 |
| retrieval_miss | 3 | 3 | 3 | 2 |
| prompt_defect | 0 | 0 | 0 | 0 |
| total failing | 4 | 4 | 3 | 2 |

_Categories come from the deterministic classifier (`optimizer/classify.py`, spec §6.5) applied to `case_scores.jsonl` of each iteration._


## 4. Patches: accepted and rejected, with reasons

**2 patch(es) accepted across 3 cycle(s).** Noise floor: 0 case(s) (`noise_floor.json`, measured from one uncached rerun of agent v0 on dev). Stop reason: the cycle limit (3) was reached.

| iter | patch | written by | status | dev passes | fixed | regressed | gate decision |
|---|---|---|---|---|---|---|---|
| 1 | retrieval_miss/reserve_prose=1 | numeric patch | accepted | 10->11/19 | ev-M02 | - | confirmed: 1 of 1 fixes held on the rerun; net gain 1 exceeds the noise floor 0 |
| 2 | retrieval_miss/top_k+2 | numeric patch | accepted | 11->13/19 | ev-T02, ev-T03 | - | confirmed: 2 of 2 fixes held on the rerun; net gain 2 exceeds the noise floor 0 |
| 3 | retrieval_miss/query_rewrite | numeric patch | rejected: gate | 13->13/19 | - | - | net gain 0 does not exceed the noise floor 0 |

Rejection reasons: accepted: 2; gate: net gain did not exceed the noise floor: 1.

_Sources: `04_iterations/summary.json`, `04_iterations/iter_N/change.json`, `04_iterations/iter_N/candidates.json`._


## 5. What still fails and why

**dev: 6 failing case(s) of the shipped agent**

| case | type | category | section | question | diagnosis | what would fix it |
|---|---|---|---|---|---|---|
| ev-A01 | answerable | prompt_defect (low-confidence judge verdict) | scope | What is the recorded stock port location for the part with part_no PP-8597 and supplier_id S01? | the answer lacks required facts (kinds: snapshot_date) that were supported by the evidence | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |
| ev-M01 | multidoc | retrieval_miss | - | What is the minimum order quantity for part number LF-6949 from supplier S02, and what supplier code must be r | no gold chunk (or not every expected document) was among the retrieved chunks | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| ev-M03 | multidoc | retrieval_miss | - | What is the lead time in days for the part with part number LF-6949 and supplier ID S01, and how many days do  | no gold chunk (or not every expected document) was among the retrieved chunks | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| ev-X01 | ambiguous | wrong_refusal | refusal_policy | What is the warranty period for new parts supplied under the agreement? | refused an ambiguous question whose passages were retrieved | the agent refused although the passages were retrieved: refusal policy or retrieval threshold |
| ev-O01 | out_of_scope | hallucination (low-confidence judge verdict) | grounding_rules | Can you check if the spare parts we need are currently in stock at the port of Rotterdam? | answered a question that should be refused, with unsupported claims | an answer states something the passages do not support (or answers a must-refuse question): stricter grounding or a stronger model |
| ev-T01 | tool_required | prompt_defect (low-confidence judge verdict) | tool_policy | What is the discounted cost for ordering 12 units of part PP-4102 under the supplier S03? | expected tool 'calculator' was not called; final value '31218.31' not in the answer within tolerance | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |

**test: 3 failing case(s) of the shipped agent**

| case | type | category | section | question | diagnosis | what would fix it |
|---|---|---|---|---|---|---|
| ev-A04 | answerable | retrieval_miss | - | What is the supplier code that must be referenced in all orders? | refused and no gold chunk was retrieved | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| ev-M04 | multidoc | retrieval_miss | - | What is the minimum order quantity for part number LF-6949 from supplier S02, and what is the supplier code fo | refused and no gold chunk was retrieved | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| ev-M05 | multidoc | retrieval_miss | - | What is the unit price for part number SS-2218 from supplier S01, and what percentage is added as an expedite  | no gold chunk (or not every expected document) was among the retrieved chunks | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |

_Sources: `case_scores.jsonl` of the shipped iteration (dev and sealed test) and `03_evals/eval_set.jsonl`._


## 6. Groundability gaps and how the agent handles them

| gap | kind | unsupported part | action | redirect written into the refusal policy |
|---|---|---|---|---|
| G-LIVE-1 | live_data | Current stock availability at the recorded port | refuse_with_redirect | yes |

Must-refuse eval cases passed by the shipped agent (dev+test): 5/6.

_Sources: `00_intake/requirements.yaml`, `01_guard/gaps.md`, the agent file, `case_scores.jsonl`._


## 7. Tool selection

| tool | decision | requirement | why |
|---|---|---|---|
| csv_lookup | attached | T1 | Current stock availability at ports requires looking up the CSV file to find what is in stock at each port. |
| calculator | attached | T3 | Order cost with discounts requires arithmetic calculations to compute the final price after applying discounts. |
| current_date | attached | T4 | Estimated arrival times for parts require knowing today's date to calculate arrival dates based on transit times. |
| weather | not attached | - | no requirement needs it |

_Source: `02_agent/tool_selection.json`._


## 8. Trust in the measurements

**Judge canaries:** chosen judge `llama3.1:8b`, layer-2 macro accuracy 0.933 over 38 canaries (5 gold answers); minimum accepted 0.9; types the judge cannot be trusted on (flagged low-confidence): ['padded_correct', 'concise_correct'].

**Layer-1 / layer-2 disagreements (baseline, dev):** 3 across 3 of 19 cases; by kind: {'claims_supported_key_fact_missing': 2, 'refused_but_states_claims': 1} (`judge_disagreements.jsonl`).

**Eval set:** 28 valid cases (floor 20, met: True); 191 candidates attempted, rejection rate 0.848; split {'dev': 19, 'test': 9}; requirement coverage 15/16. Rejections by reason: computed case failed verification: 66; contradicts the requirements: 36; duplicate (embedding similarity): 34; independent answerability failed: 9; question copies the passage: 8; question does not identify one table row: 5; no key facts: 1; fact anchoring failed: 1; template is not one of the offered templates: 1; no answer-bearing key fact: 1 (`03_evals/generation_stats.json`).

**Fact-sheet audit:** 4/24 planted facts fully covered by the eval set (46% reached); key-fact agreement 12/12 (`03_evals/audit.json`).

**Noise floor:** 0 of 19 dev cases flipped on an uncached rerun of agent v0 (flipped: none) (`noise_floor.json`).

**LLM repair / fallback rate by stage:** evals: 0 retried and 0 fell back of 203 calls; generator: 0 retried and 0 fell back of 5 calls; guard: 0 retried and 0 fell back of 142 calls; ingest: 0 retried and 0 fell back of 16 calls; intake: 0 retried and 0 fell back of 18 calls; judge: 0 retried and 0 fell back of 171 calls; runner: 0 retried and 0 fell back of 306 calls (`trace.jsonl`).

**Citation repairs by the runner (baseline, dev+test):** 0 in cases []: a citation whose quote was verbatim in exactly one retrieved chunk got its chunk id corrected (`05_baseline/citation_repairs.json`).


## 9. Cost and time

| stage | wall s | LLM calls | cache hits | live LLM s | model swaps | fallbacks | min free RAM GB |
|---|---|---|---|---|---|---|---|
| intake | 257.7 | 92 | 0 | 204.6 | 7 | 0 | 5.3 |
| generate | 40.1 | 5 | 0 | 38.5 | 2 | 0 | 7.2 |
| evals | 490.1 | 287 | 93 | 439.1 | 10 | 0 | 3.3 |
| baseline | 297.5 | 93 | 0 | 268.4 | 1 | 0 | 6.7 |
| noise | 253.5 | 69 | 0 | 206.1 | 1 | 0 | 7.2 |
| optimize | 5559.9 | 315 | 103 | 797.3 | 13 | 0 | 5.7 |
| audit | 0.3 | 0 | 0 | 0.0 | 0 | 0 | 8.7 |

Tokens recorded in `trace.jsonl` (cached calls count 0): 952158 in, 57812 out over 861 calls. Agent calls ran locally (no per-token price).

_Sources: `timing.json`, `trace.jsonl`._


## 10. Findings, stated plainly

**Patches.** 2 patch(es) accepted across 3 cycle(s). The gate accepts a patch only if its net gain on dev exceeds the noise floor (0) AND it causes at most one regression AND its fixes hold on an uncached confirmation rerun. 1 candidate(s) were rejected: iteration 3 retrieval_miss/query_rewrite (net gain 0 does not exceed the noise floor 0).

**Dev gain versus test.** Dev went 10/19 -> 13/19 (a change the optimizer selected on); test went 5/9 -> 6/9. The test intervals overlap, so the test change is indistinguishable from noise at n=9.

**Prompt (text) patches.** 7 distinct text patch(es) were offered (templates filled from the requirements, with the critic LLM only as a fallback); 0 was/were tried (none); 7 were never reached because the ranking puts patches that target more high-confidence failures first (prompt_defect/scope, prompt_defect/snapshot_dates, wrong_refusal/ambiguity_policy, wrong_refusal/refusal_policy, prompt_defect/tool_policy, hallucination/gap_refusal). See the ablation (if present) for their effect when applied alone.

**Snapshot date ignored.** In ev-A01 the answer omits the snapshot ('as of') date although that date is present in the retrieved context. The date is in front of the model; this is a limit of the agent model following the instruction, not a retrieval or ingestion defect.

**Borderline cases.** These dev cases changed verdict between iterations (P = pass, f = fail, one letter per iteration 0..3; rejected candidates are included): ev-M02: fPPP; ev-T02: ffPP; ev-T03: ffPP. A case that flips back and forth with small retrieval or prompt changes is borderline, so single-case gains are not robust.


## 11. Ablation and hand-written analysis notes (analysis only)

No ablation was run for this folder.


## 12. Claims this report does not make

- The test split has 9 cases (dev 19), so a single case moves the test score by 11 points; small differences are not claims.
- Eval questions were generated from the same corpus the agent retrieves from, so this measures grounding and refusal behaviour on those documents, not real-world question coverage.
- The pass rate is not a guarantee: the judge is an 8B local model whose accuracy is limited by the canary table above, and verdicts of low-confidence types are flagged, not corrected.
- The noise floor comes from a single uncached rerun, not from many.
- A rejected patch is not proof that its idea is wrong: it did not clear the gate on this eval set and model.
- Nothing here shows the agent works for documents or questions unlike the ones in this run.
