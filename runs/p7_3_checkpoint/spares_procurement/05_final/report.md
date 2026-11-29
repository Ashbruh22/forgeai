# ShipSpareAssistant: build report

- Brief: "Our technical superintendents need help finding ship spares, comparing suppliers, estimating order cost with discounts, and knowing when parts will arrive. It should also tell them what's in stock right now at each port."
- Purpose: Help technical superintendents find ship spares, compare suppliers, estimate costs, and track inventory.
- Models (`manifest.json`): {'agent': {'name': 'qwen3:8b', 'temperature': 0.1, 'seed': 7, 'digest': '500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41', 'num_ctx': 6144}, 'judge': {'name': 'llama3.1:8b', 'temperature': 0.0, 'seed': 7, 'digest': '46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e', 'num_ctx': 4096}}
- Eval set sha256: `93e6cd3e41502663...`; judge fingerprint: `75630c97db01b2b7...` (both frozen before scoring; a change stops the run)

## 1. Headline

**Shipped agent:** the agent after iteration 1 (the last accepted patch), `05_final/agent.yaml`.

|  | dev (the optimizer saw it) | test (sealed from the optimizer) |
|---|---|---|
| baseline v0 | 12/20 (60%, 95% CI 39-78%) | 5/8 (62%, 95% CI 31-86%) |
| shipped agent | 15/20 (75%, 95% CI 53-89%) | 5/8 (62%, 95% CI 31-86%) |

_Sources: `05_baseline/dev/scorecard.json`, `05_baseline/sealed/test_scorecard.json`, `04_iterations/iter_1/dev/scorecard.json`, `05_baseline/sealed/iter_1/test_scorecard.json`._

**Read these with the intervals:** the test split has 8 cases, so one case moves the test score by 12 points and the 95% intervals are wide. A difference smaller than the interval is not evidence of a change.


## 2. Per-iteration scorecard

| iter | patch | status | dev pass | test pass | grounded (dev) | key-fact recall | citation valid | retrieval hit@k | refusal recall | refusal precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline v0 | - | 60% | 62% | 73% | 69% | 93% | 85% | 86% | 67% |
| 1 | retrieval_miss/top_k+2 | accepted | 75% | 62% | 91% | 69% | 100% | 85% | 100% | 78% |
| 2 | retrieval_miss/query_rewrite | rejected: gate | 65% | 62% | 82% | 69% | 100% | 85% | 86% | 67% |
| 3 | retrieval_miss/top_k+2 | rejected: gate | 75% | 62% | 82% | 69% | 100% | 85% | 100% | 78% |

_Sources: `05_baseline/dev/scorecard.json`, `04_iterations/iter_N/dev/scorecard.json`, `05_baseline/sealed/**/test_scorecard.json`, `04_iterations/summary.json`. Rejected iterations show the CANDIDATE's scores; they were reverted and not shipped._


## 3. Failure categories per iteration

**dev**

| category | iter 0 | iter 1 | iter 2 | iter 3 |
|---|---|---|---|---|
| hallucination | 2 | 1 | 2 | 1 |
| wrong_refusal | 1 | 0 | 1 | 0 |
| retrieval_miss | 3 | 2 | 2 | 2 |
| prompt_defect | 2 | 2 | 2 | 2 |
| total failing | 8 | 5 | 7 | 5 |

**test**

| category | iter 0 | iter 1 | iter 2 | iter 3 |
|---|---|---|---|---|
| hallucination | 0 | 0 | 0 | 0 |
| wrong_refusal | 0 | 0 | 0 | 0 |
| retrieval_miss | 2 | 2 | 2 | 2 |
| prompt_defect | 1 | 1 | 1 | 1 |
| total failing | 3 | 3 | 3 | 3 |

_Categories come from the deterministic classifier (`optimizer/classify.py`, spec §6.5) applied to `case_scores.jsonl` of each iteration._


## 4. Patches: accepted and rejected, with reasons

**1 patch(es) accepted across 3 cycle(s).** Noise floor: 0 case(s) (`noise_floor.json`, measured from one uncached rerun of agent v0 on dev). Stop reason: plateau: two consecutive cycles produced no accepted patch.

| iter | patch | written by | status | dev passes | fixed | regressed | gate decision |
|---|---|---|---|---|---|---|---|
| 1 | retrieval_miss/top_k+2 | numeric patch | accepted | 12->15/20 | sp-M01, sp-O08, sp-X01 | - | confirmed: 3 of 3 fixes held on the rerun; net gain 3 exceeds the noise floor 0 |
| 2 | retrieval_miss/query_rewrite | numeric patch | rejected: gate | 15->13/20 | - | sp-O08, sp-X01 | 2 cases regressed (at most 1 allowed) |
| 3 | retrieval_miss/top_k+2 | numeric patch | rejected: gate | 15->15/20 | - | - | net gain 0 does not exceed the noise floor 0 |

Rejection reasons: accepted: 1; gate: more than one regression: 1; gate: net gain did not exceed the noise floor: 1.

_Sources: `04_iterations/summary.json`, `04_iterations/iter_N/change.json`, `candidates.json`._


## 5. What still fails and why

**dev: 5 failing case(s) of the shipped agent**

| case | type | category | section | question | diagnosis | what would fix it |
|---|---|---|---|---|---|---|
| sp-A01 | answerable | prompt_defect | scope | What is the stock port for the part number PP-8597 from supplier S01? | the answer lacks required facts (kinds: snapshot_date) that were supported by the evidence | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |
| sp-A03 | answerable | hallucination (low-confidence judge verdict) | grounding_rules | What is the discount rate for orders valued between USD 15,000 and USD 49,999? | the identifier s01 is in neither the context nor a tool result; the number(s) s01 appear in neither the context, the tool results nor the question | an answer states something the passages do not support (or answers a must-refuse question): stricter grounding or a stronger model |
| sp-A09 | answerable | retrieval_miss | - | How many days do customers have to pay for goods after receiving an invoice? | refused and no gold chunk was retrieved | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| sp-M02 | multidoc | retrieval_miss | - | What are the payment terms for invoices in both documents, specifically how long customers have to make paymen | refused and no gold chunk was retrieved | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| sp-T04 | tool_required | prompt_defect | tool_policy | What is the discounted cost for ordering 49 units of part AC-4539 from supplier S03? | final value '34166.33' not in the answer within tolerance | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |

**test: 3 failing case(s) of the shipped agent**

| case | type | category | section | question | diagnosis | what would fix it |
|---|---|---|---|---|---|---|
| sp-A08 | answerable | retrieval_miss | - | How long does the buyer have to make payment after receiving an invoice? | refused and no gold chunk was retrieved | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| sp-M03 | multidoc | retrieval_miss | - | What are the warranty period for new parts under S03 and the minimum order quantity for part number VC-9668 fr | refused and no gold chunk was retrieved | the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library |
| sp-T02 | tool_required | prompt_defect | citation_rules | What is the discounted cost for ordering 15 units of part MT-2474 under the S03 supplier? | wrong or invalid citation: the expected source was not cited | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |

_Sources: `case_scores.jsonl` of the shipped iteration (dev and sealed test) and `03_evals/eval_set.jsonl`._


## 6. Groundability gaps and how the agent handles them

| gap | kind | unsupported part | action | redirect written into the refusal policy |
|---|---|---|---|---|
| G-LIVE-1 | live_data | What is the current availability status of the item at each port? | refuse_with_redirect | yes |

Must-refuse eval cases passed by the shipped agent (dev+test): 10/10.

_Sources: `00_intake/requirements.yaml`, `01_guard/gaps.md`, the agent file, `case_scores.jsonl`._


## 7. Tool selection

| tool | decision | requirement | why |
|---|---|---|---|
| csv_lookup | attached | T1 | The tool is needed to find what is in stock at each port by filtering the CSV file. |
| calculator | attached | T3 | The tool is needed to calculate the cost with discounts accurately. |
| current_date | attached | T4 | The tool is needed to determine when the parts will arrive from today's date. |
| weather | not attached | - | no requirement needs it |

_Source: `02_agent/tool_selection.json`._


## 8. Trust in the measurements

**Judge canaries:** chosen judge `llama3.1:8b`, layer-2 macro accuracy 0.938 over 246 canaries (35 gold answers); minimum accepted 0.9; types the judge cannot be trusted on (flagged low-confidence): ['padded_correct'].

**Layer-1 / layer-2 disagreements (baseline, dev):** 2 across 2 of 20 cases; by kind: {'layer1_passes_layer2_ungrounded': 1, 'claims_supported_key_fact_missing': 1} (`judge_disagreements.jsonl`).

**Eval set:** 28 valid cases (floor 20, met: True); 138 candidates attempted, rejection rate 0.783; split {'dev': 20, 'test': 8}; requirement coverage 18/18. Rejections by reason: computed case failed verification: 47; question does not identify one table row: 18; independent answerability failed: 11; duplicate (embedding similarity): 9; question copies the passage: 8; contradicts the requirements: 4; template is not one of the offered templates: 3; no key facts: 2; no answer-bearing key fact: 2; the corpus can answer it: 2; the merged question dropped one of the two questions: 1; asks for a value the key facts do not determine: 1 (`03_evals/generation_stats.json`).

**Fact-sheet audit:** 4/24 planted facts fully covered by the eval set (38% reached); key-fact agreement 10/10 (`03_evals/audit.json`).

**Noise floor:** 0 of 20 dev cases flipped on an uncached rerun of agent v0 (flipped: none) (`noise_floor.json`).

**LLM repair / fallback rate by stage:** judge: 0 retried and 0 fell back of 54 calls; runner: 0 retried and 0 fell back of 193 calls (`trace.jsonl`).

**Citation repairs by the runner (baseline, dev+test):** 1 in cases ['sp-T02']: a citation whose quote was verbatim in exactly one retrieved chunk got its chunk id corrected (`05_baseline/citation_repairs.json`).


## 9. Cost and time

| stage | wall s | LLM calls | cache hits | live LLM s | model swaps | fallbacks | min free RAM GB |
|---|---|---|---|---|---|---|---|
| optimize | 72.9 | 247 | 236 | 58.0 | 1 | 0 | 6.1 |

Tokens recorded in `trace.jsonl` (cached calls count 0): 30936 in, 1434 out over 247 calls. Agent calls ran locally (no per-token price).

_Sources: `timing.json`, `trace.jsonl`._


## 10. Findings, stated plainly

**Patches.** 1 patch(es) accepted across 3 cycle(s). The gate accepts a patch only if its net gain on dev exceeds the noise floor (0) AND it causes at most one regression AND its fixes hold on an uncached confirmation rerun. 2 candidate(s) were rejected: iteration 2 retrieval_miss/query_rewrite (2 cases regressed (at most 1 allowed)); iteration 3 retrieval_miss/top_k+2 (net gain 0 does not exceed the noise floor 0).

**Dev gain versus test.** Dev went 12/20 -> 15/20 (a change the optimizer selected on); test went 5/8 -> 5/8. The test intervals overlap, so the test change is indistinguishable from noise at n=8. The dev gain did NOT carry to the test split.

**Prompt (text) patches.** 7 distinct text patch(es) were offered (templates filled from the requirements, with the critic LLM only as a fallback); 0 was/were tried (none); 7 were never reached because the ranking puts patches that target more high-confidence failures first (wrong_refusal/ambiguity_policy, wrong_refusal/refusal_policy, prompt_defect/tool_policy, hallucination/grounding_rules, prompt_defect/snapshot_dates, prompt_defect/scope). See the ablation (if present) for their effect when applied alone.

**Snapshot date ignored.** In sp-A01 the answer omits the snapshot ('as of') date although that date is present in the retrieved context. The date is in front of the model; this is a limit of the agent model following the instruction, not a retrieval or ingestion defect.

**Failures decided only by the layer-2 judge.** Every deterministic check passed (format, status, key facts, citations, tools) and the case failed only because the judge model called a claim unsupported: sp-A03 (dev): the identifier s01 is in neither the context nor a tool result / the number(s) s01 appear in neither the context, the tool results nor the question. These are suspected judge false positives (a known weakness of an 8B judge). The judge is frozen during optimisation, so they were not tuned away.

**Borderline cases.** These dev cases changed verdict between iterations (P = pass, f = fail, one letter per iteration 0..3; rejected candidates are included): sp-M01: fPPP; sp-X01: fPfP; sp-O08: fPfP. A case that flips back and forth with small retrieval or prompt changes is borderline, so single-case gains are not robust.

**Ablation versus the shipped agent.** hallucination/gap_refusal fixed sp-O08 when applied alone (regressed: sp-T01). A patch can therefore work in the ablation and still not be shipped by the loop, because the loop ranks candidates by the high-confidence failures they target and gates them on net gain over the noise floor.


## 11. Ablation and hand-written analysis notes (analysis only)

**Analysis only, NOT part of the factory run:** each patch applied once, alone, to agent v0 of this run, dev split only, no gate and no confirmation (`scripts/p7_ablation.py`).

| patch | dev (before -> after) | fixed | regressed |
|---|---|---|---|
| hallucination/gap_refusal | 12/20 -> 12/20 | sp-O08 | sp-T01 |
| prompt_defect/snapshot_dates | 12/20 -> 11/20 | - | sp-T01 |
| wrong_refusal/ambiguity_policy | 12/20 -> 11/20 | - | sp-T01 |

_Source: `ablation/*.json`._

**Hand-written analysis notes for this folder (from the single-case diagnosis runs `scripts/p7_diag.py`; not generated by the factory).**

- **sp-T01 and the word "units".** Under v0 the answer is "...is 10." and passes. Under each of the three ablation patches the answer is "...is 10 units.": value, citation and tool call are right and every deterministic check passes, but the layer-2 judge flags "nothing says the unit is units" as unsupported. This is a judge false positive on an added unit word that any prompt change can trigger; it is not caused by the wording of one template. The judge is frozen, so it was not tuned.
- **Snapshot date (sp-A01).** The retrieved chunk `spares_catalogue.csv#c208` ends with `snapshot_date: 2026-11-01` and the answer cites that very row, yet the answer does not say "as of". With the `snapshot_dates` rule in the scope section the answer is unchanged. The model has the date and ignores the instruction (model limit, not ingestion).
- **Why `gap_refusal` was not shipped.** It fixed sp-O08 in the ablation, but sp-O08 is a low-confidence failure, so the patch targets 0 high-confidence failures and the retrieval patches ranked first in every cycle.
- **Borderline cases.** sp-X01 and sp-O08 pass or fail depending on retrieval settings (see the borderline line in section 10).


## 12. Claims this report does not make

- The test split has 8 cases (dev 20), so a single case moves the test score by 12 points; small differences are not claims.
- Eval questions were generated from the same corpus the agent retrieves from, so this measures grounding and refusal behaviour on those documents, not real-world question coverage.
- The pass rate is not a guarantee: the judge is an 8B local model whose accuracy is limited by the canary table above, and verdicts of low-confidence types are flagged, not corrected.
- The noise floor comes from a single uncached rerun, not from many.
- A rejected patch is not proof that its idea is wrong: it did not clear the gate on this eval set and model.
- Nothing here shows the agent works for documents or questions unlike the ones in this run.
