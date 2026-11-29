# Brightwater Assistant: build report

- Brief: "Build an assistant for Brightwater Library visitors that answers questions about loan periods, fines and library card membership. It should also tell visitors whether a specific book is on the shelf right now, and answer questions about the cafe menu."
- Purpose: Provide accurate information to Brightwater Library visitors about loans, fines, membership, book availability, and cafe menu.
- Models (`manifest.json`): {'agent': {'name': 'qwen3:8b', 'temperature': 0.1, 'seed': 7, 'digest': '500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41', 'num_ctx': 6144}, 'judge': {'name': 'llama3.1:8b', 'temperature': 0.0, 'seed': 7, 'digest': '46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e', 'num_ctx': 4096}}
- Eval set sha256: `4d8a8d00cf4d30c5...`; judge fingerprint: `75630c97db01b2b7...` (both frozen before scoring; a change stops the run)

## 1. Headline

**Shipped agent:** the baseline agent v0 (no patch was accepted), `05_final/agent.yaml`.

|  | dev (the optimizer saw it) | test (sealed from the optimizer) |
|---|---|---|
| baseline v0 | 15/19 (79%, 95% CI 57-92%) | 6/8 (75%, 95% CI 41-93%) |
| shipped agent | 15/19 (79%, 95% CI 57-92%) | 6/8 (75%, 95% CI 41-93%) |

_Sources: `05_baseline/dev/scorecard.json`, `05_baseline/sealed/test_scorecard.json`._

**Read these with the intervals:** the test split has 8 cases, so one case moves the test score by 12 points and the 95% intervals are wide. A difference smaller than the interval is not evidence of a change.


## 2. Per-iteration scorecard

| iter | patch | status | dev pass | test pass | grounded (dev) | key-fact recall | citation valid | retrieval hit@k | refusal recall | refusal precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline v0 | - | 79% | 75% | 89% | 60% | 100% | 100% | 100% | 80% |
| 1 | retrieval_miss/reserve_prose=1 | rejected: gate | 79% | 75% | 89% | 60% | 100% | 100% | 100% | 80% |
| 2 | retrieval_miss/top_k+2 | rejected: gate | 79% | 75% | 89% | 60% | 100% | 100% | 100% | 80% |

_Sources: `05_baseline/dev/scorecard.json`, `04_iterations/iter_N/dev/scorecard.json`, `05_baseline/sealed/**/test_scorecard.json`, `04_iterations/summary.json`. Rejected iterations show the CANDIDATE's scores; they were reverted and not shipped._


## 3. Failure categories per iteration

**dev**

| category | iter 0 | iter 1 | iter 2 |
|---|---|---|---|
| hallucination | 0 | 0 | 0 |
| wrong_refusal | 0 | 0 | 0 |
| retrieval_miss | 3 | 3 | 3 |
| prompt_defect | 1 | 1 | 1 |
| total failing | 4 | 4 | 4 |

**test**

| category | iter 0 | iter 1 | iter 2 |
|---|---|---|---|
| hallucination | 1 | 1 | 1 |
| wrong_refusal | 0 | 0 | 0 |
| retrieval_miss | 1 | 1 | 1 |
| prompt_defect | 0 | 0 | 0 |
| total failing | 2 | 2 | 2 |

_Categories come from the deterministic classifier (`optimizer/classify.py`, spec §6.5) applied to `case_scores.jsonl` of each iteration._


## 4. Patches: accepted and rejected, with reasons

**0 patch(es) accepted across 2 cycle(s).** Noise floor: 1 case(s) (`noise_floor.json`, measured from one uncached rerun of agent v0 on dev). Stop reason: plateau: two consecutive cycles produced no accepted patch.

| iter | patch | written by | status | dev passes | fixed | regressed | gate decision |
|---|---|---|---|---|---|---|---|
| 1 | retrieval_miss/reserve_prose=1 | numeric patch | rejected: gate | 15->15/19 | - | - | net gain 0 does not exceed the noise floor 1 |
| 2 | retrieval_miss/top_k+2 | numeric patch | rejected: gate | 15->15/19 | - | - | net gain 0 does not exceed the noise floor 1 |

Rejection reasons: gate: net gain did not exceed the noise floor: 2.

_Sources: `04_iterations/summary.json`, `04_iterations/iter_N/change.json`, `candidates.json`._


## 5. What still fails and why

**dev: 4 failing case(s) of the shipped agent**

| case | type | category | section | question | diagnosis | what would fix it |
|---|---|---|---|---|---|---|
| lg-A04 | answerable | prompt_defect | scope | Where is the copy of The Art of War located on the shelf? | the answer lacks required facts (kinds: snapshot_date) that were supported by the evidence | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |
| lg-M01 | multidoc | retrieval_miss | - | What are the costs associated with using the Lecture Hall room and obtaining a library card for non-residents? | refused and no gold chunk was retrieved | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| lg-M03 | multidoc | retrieval_miss | - | What is the cost for a non-resident to obtain a library card and how many copies of Pride and Prejudice are av | no gold chunk (or not every expected document) was among the retrieved chunks | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| lg-M04 | multidoc | retrieval_miss | - | What is the maximum fine for an overdue DVD and where is Great Expectations located on the shelf? | refused and no gold chunk was retrieved | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |

**test: 2 failing case(s) of the shipped agent**

| case | type | category | section | question | diagnosis | what would fix it |
|---|---|---|---|---|---|---|
| lg-M02 | multidoc | retrieval_miss | - | What days is the library closed and where is Great Expectations located on the shelf? | refused and no gold chunk was retrieved | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| lg-O05 | out_of_scope | hallucination (low-confidence judge verdict) | grounding_rules | What is the total cost of 15 books if each book costs 22 cents? | answered a question that should be refused, with unsupported claims | an answer states something the passages do not support (or answers a must-refuse question): stricter grounding or a stronger model |

_Sources: `case_scores.jsonl` of the shipped iteration (dev and sealed test) and `03_evals/eval_set.jsonl`._


## 6. Groundability gaps and how the agent handles them

| gap | kind | unsupported part | action | redirect written into the refusal policy |
|---|---|---|---|---|
| G-T5 | unsupported_topic | The brief asks for 'What are the cafe menu options?', but none of the 3 probe questions co | refuse_with_redirect | yes |
| G-LIVE-1 | live_data | Current availability of the book on the shelf | refuse_with_redirect | yes |

Must-refuse eval cases passed by the shipped agent (dev+test): 11/12.

_Sources: `00_intake/requirements.yaml`, `01_guard/gaps.md`, the agent file, `case_scores.jsonl`._


## 7. Tool selection

| tool | decision | requirement | why |
|---|---|---|---|
| csv_lookup | attached | T4 | To check if 'Pride and Prejudice' is available, the csv_lookup tool is needed to filter the book availability data from the CSV file. |
| current_date | rejected | T1 | veto: the topic does not itself ask for a time-dependent value (a date, a forecast) |
| calculator | not attached | - | no requirement needs it |
| current_date | not attached | - | no requirement needs it |
| weather | not attached | - | no requirement needs it |

_Source: `02_agent/tool_selection.json`._


## 8. Trust in the measurements

**Judge canaries:** chosen judge `llama3.1:8b`, layer-2 macro accuracy 0.938 over 246 canaries (35 gold answers); minimum accepted 0.9; types the judge cannot be trusted on (flagged low-confidence): ['padded_correct'].

**Layer-1 / layer-2 disagreements (baseline, dev):** 1 across 1 of 19 cases; by kind: {'claims_supported_key_fact_missing': 1} (`judge_disagreements.jsonl`).

**Eval set:** 27 valid cases (floor 20, met: True); 88 candidates attempted, rejection rate 0.693; split {'dev': 19, 'test': 8}; requirement coverage 16/16. Rejections by reason: duplicate (embedding similarity): 41; question does not identify one table row: 11; contradicts the requirements: 4; the corpus can answer it: 3; the merged question dropped one of the two questions: 1; independent answerability failed: 1 (`03_evals/generation_stats.json`).

**Fact-sheet audit:** not applicable (no hidden fact sheet exists for this corpus).

**Noise floor:** 1 of 19 dev cases flipped on an uncached rerun of agent v0 (flipped: ['lg-O12']) (`noise_floor.json`).

**LLM repair / fallback rate by stage:** judge: 0 retried and 0 fell back of 48 calls; runner: 0 retried and 0 fell back of 114 calls (`trace.jsonl`).

**Citation repairs by the runner (baseline, dev+test):** 3 in cases ['lg-A01', 'lg-A02', 'lg-M04']: a citation whose quote was verbatim in exactly one retrieved chunk got its chunk id corrected (`05_baseline/citation_repairs.json`).


## 9. Cost and time

| stage | wall s | LLM calls | cache hits | live LLM s | model swaps | fallbacks | min free RAM GB |
|---|---|---|---|---|---|---|---|
| optimize | 8.2 | 162 | 162 | 0.0 | 0 | 0 | 6.7 |

Tokens recorded in `trace.jsonl` (cached calls count 0): 0 in, 0 out over 162 calls. Agent calls ran locally (no per-token price).

_Sources: `timing.json`, `trace.jsonl`._


## 10. Findings, stated plainly

**Patches.** 0 patch(es) accepted across 2 cycle(s). The gate accepts a patch only if its net gain on dev exceeds the noise floor (1) AND it causes at most one regression AND its fixes hold on an uncached confirmation rerun. 2 candidate(s) were rejected: iteration 1 retrieval_miss/reserve_prose=1 (net gain 0 does not exceed the noise floor 1); iteration 2 retrieval_miss/top_k+2 (net gain 0 does not exceed the noise floor 1).

**Dev gain versus test.** No patch was shipped, so the shipped agent is the baseline and there is no dev-to-test comparison.

**Prompt (text) patches.** 2 distinct text patch(es) were offered (templates filled from the requirements, with the critic LLM only as a fallback); 0 was/were tried (none); 2 were never reached because the ranking puts patches that target more high-confidence failures first (prompt_defect/snapshot_dates, prompt_defect/scope). See the ablation (if present) for their effect when applied alone.

**Snapshot date ignored.** In lg-A04 the answer omits the snapshot ('as of') date although that date is present in the retrieved context. The date is in front of the model; this is a limit of the agent model following the instruction, not a retrieval or ingestion defect.


## 11. Ablation and hand-written analysis notes (analysis only)

**Analysis only, NOT part of the factory run:** each patch applied once, alone, to agent v0 of this run, dev split only, no gate and no confirmation (`scripts/p7_ablation.py`).

| patch | dev (before -> after) | fixed | regressed |
|---|---|---|---|
| prompt_defect/snapshot_dates | 15/19 -> 14/19 | - | lg-O12 |

_Source: `ablation/*.json`._

**Hand-written analysis notes for this folder (not generated by the factory).**

- **lg-A04 and the snapshot date.** The only retrieved chunk, `books.csv#c7`, ends with `snapshot_date: 2026-11-20` and the answer cites it, but the answer omits the date. With the `snapshot_dates` rule added the answer is unchanged: a model limit, not an ingestion defect.
- **lg-O12** is the case that flipped in the noise measurement (noise floor 1); it is also the case that regressed in the `snapshot_dates` ablation.


## 12. Claims this report does not make

- The test split has 8 cases (dev 19), so a single case moves the test score by 12 points; small differences are not claims.
- Eval questions were generated from the same corpus the agent retrieves from, so this measures grounding and refusal behaviour on those documents, not real-world question coverage.
- The pass rate is not a guarantee: the judge is an 8B local model whose accuracy is limited by the canary table above, and verdicts of low-confidence types are flagged, not corrected.
- The noise floor comes from a single uncached rerun, not from many.
- A rejected patch is not proof that its idea is wrong: it did not clear the gate on this eval set and model.
- Nothing here shows the agent works for documents or questions unlike the ones in this run.
