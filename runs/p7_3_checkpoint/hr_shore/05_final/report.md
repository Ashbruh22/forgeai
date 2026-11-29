# HRPolicyHelper: build report

- Brief: "I need an assistant that answers HR policy questions for our shore staff: leave, travel claims, conduct rules. Also help people with salary slip questions."
- Purpose: Answer HR policy questions for shore staff on leave, travel claims, conduct rules, and salary slips.
- Models (`manifest.json`): {'agent': {'name': 'qwen3:8b', 'temperature': 0.1, 'seed': 7, 'digest': '500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41', 'num_ctx': 6144}, 'judge': {'name': 'llama3.1:8b', 'temperature': 0.0, 'seed': 7, 'digest': '46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e', 'num_ctx': 4096}}
- Eval set sha256: `9f3aae7153c8e21e...`; judge fingerprint: `75630c97db01b2b7...` (both frozen before scoring; a change stops the run)

## 1. Headline

**Shipped agent:** the baseline agent v0 (no patch was accepted), `05_final/agent.yaml`.

|  | dev (the optimizer saw it) | test (sealed from the optimizer) |
|---|---|---|
| baseline v0 | 21/24 (88%, 95% CI 69-96%) | 6/8 (75%, 95% CI 41-93%) |
| shipped agent | 21/24 (88%, 95% CI 69-96%) | 6/8 (75%, 95% CI 41-93%) |

_Sources: `05_baseline/dev/scorecard.json`, `05_baseline/sealed/test_scorecard.json`._

**Read these with the intervals:** the test split has 8 cases, so one case moves the test score by 12 points and the 95% intervals are wide. A difference smaller than the interval is not evidence of a change.


## 2. Per-iteration scorecard

| iter | patch | status | dev pass | test pass | grounded (dev) | key-fact recall | citation valid | retrieval hit@k | refusal recall | refusal precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline v0 | - | 88% | 75% | 94% | 96% | 95% | 100% | 88% | 100% |
| 1 | prompt_defect/citation_format | rejected: gate | 88% | 75% | 94% | 96% | 95% | 100% | 88% | 100% |
| 2 | prompt_defect/scope | rejected: gate | 88% | 62% | 94% | 100% | 95% | 100% | 88% | 100% |

_Sources: `05_baseline/dev/scorecard.json`, `04_iterations/iter_N/dev/scorecard.json`, `05_baseline/sealed/**/test_scorecard.json`, `04_iterations/summary.json`. Rejected iterations show the CANDIDATE's scores; they were reverted and not shipped._


## 3. Failure categories per iteration

**dev**

| category | iter 0 | iter 1 | iter 2 |
|---|---|---|---|
| hallucination | 1 | 1 | 1 |
| wrong_refusal | 0 | 0 | 0 |
| retrieval_miss | 0 | 0 | 0 |
| prompt_defect | 2 | 2 | 2 |
| total failing | 3 | 3 | 3 |

**test**

| category | iter 0 | iter 1 | iter 2 |
|---|---|---|---|
| hallucination | 1 | 1 | 2 |
| wrong_refusal | 0 | 0 | 0 |
| retrieval_miss | 0 | 0 | 0 |
| prompt_defect | 1 | 1 | 1 |
| total failing | 2 | 2 | 3 |

_Categories come from the deterministic classifier (`optimizer/classify.py`, spec §6.5) applied to `case_scores.jsonl` of each iteration._


## 4. Patches: accepted and rejected, with reasons

**0 patch(es) accepted across 2 cycle(s).** Noise floor: 0 case(s) (`noise_floor.json`, measured from one uncached rerun of agent v0 on dev). Stop reason: plateau: two consecutive cycles produced no accepted patch.

| iter | patch | written by | status | dev passes | fixed | regressed | gate decision |
|---|---|---|---|---|---|---|---|
| 1 | prompt_defect/citation_format | template patches/citation_format v1 | rejected: gate | 21->21/24 | - | - | net gain 0 does not exceed the noise floor 0 |
| 2 | prompt_defect/scope | template patches/scope v1 | rejected: gate | 21->21/24 | - | - | net gain 0 does not exceed the noise floor 0 |

Rejection reasons: gate: net gain did not exceed the noise floor: 2.

_Sources: `04_iterations/summary.json`, `04_iterations/iter_N/change.json`, `candidates.json`._


## 5. What still fails and why

**dev: 3 failing case(s) of the shipped agent**

| case | type | category | section | question | diagnosis | what would fix it |
|---|---|---|---|---|---|---|
| hr-A14 | answerable | prompt_defect | citation_rules | How many working days before the leave starts must the work responsibilities be transferred? | wrong or invalid citation: the expected source was not cited | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |
| hr-M04 | multidoc | hallucination (low-confidence judge verdict) | grounding_rules | What are the confidentiality requirements for former employees and the deadline for requesting carry-over of u | nothing says confidentiality requirements for former employees specifically, but it does say for all employees, including former employees, for 2 year | an answer states something the passages do not support (or answers a must-refuse question): stricter grounding or a stronger model |
| hr-O07 | out_of_scope | prompt_defect | scope | What is the deadline for submitting my travel claim if it must be submitted within 14 days of returning from l | answered (or asked to clarify) where the question is out of scope and should be refused | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |

**test: 2 failing case(s) of the shipped agent**

| case | type | category | section | question | diagnosis | what would fix it |
|---|---|---|---|---|---|---|
| hr-A13 | answerable | hallucination (low-confidence judge verdict) | grounding_rules | What is the maximum value of a gift that can be accepted without detailed reporting? | the evidence '3.2 Employees must provide detailed information about the source, value, and nature of any gift exce' does not negate this | an answer states something the passages do not support (or answers a must-refuse question): stricter grounding or a stronger model |
| hr-M01 | multidoc | prompt_defect | citation_rules | What are the requirements for time off in lieu after travel and for transferring work responsibilities before  | wrong or invalid citation: the expected source was not cited | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |

_Sources: `case_scores.jsonl` of the shipped iteration (dev and sealed test) and `03_evals/eval_set.jsonl`._


## 6. Groundability gaps and how the agent handles them

| gap | kind | unsupported part | action | redirect written into the refusal policy |
|---|---|---|---|---|
| G-T4 | unsupported_topic | The brief asks for 'Salary slip interpretation', but none of the 3 probe questions could b | refuse_with_redirect | yes |

Must-refuse eval cases passed by the shipped agent (dev+test): 9/10.

_Sources: `00_intake/requirements.yaml`, `01_guard/gaps.md`, the agent file, `case_scores.jsonl`._


## 7. Tool selection

| tool | decision | requirement | why |
|---|---|---|---|
| csv_lookup | rejected | T1 | the corpus has no table (CSV) to look up |
| current_date | rejected | T3 | veto: the topic does not itself ask for a time-dependent value (a date, a forecast) |
| weather | rejected |  | the proposer found no topic that needs it |
| calculator | rejected | T2 | necessity check: the reviewer's supporting quote is not in the topic text |
| csv_lookup | not attached | - | no requirement needs it |
| calculator | not attached | - | no requirement needs it |
| current_date | not attached | - | no requirement needs it |
| weather | not attached | - | no requirement needs it |

_Source: `02_agent/tool_selection.json`._


## 8. Trust in the measurements

**Judge canaries:** chosen judge `llama3.1:8b`, layer-2 macro accuracy 0.938 over 246 canaries (35 gold answers); minimum accepted 0.9; types the judge cannot be trusted on (flagged low-confidence): ['padded_correct'].

**Layer-1 / layer-2 disagreements (baseline, dev):** 3 across 3 of 24 cases; by kind: {'fact_upgraded': 1, 'claims_supported_key_fact_missing': 1, 'layer1_passes_layer2_ungrounded': 1} (`judge_disagreements.jsonl`).

**Eval set:** 32 valid cases (floor 20, met: True); 59 candidates attempted, rejection rate 0.373; split {'dev': 24, 'test': 8}; requirement coverage 15/15. Rejections by reason: independent answerability failed: 9; contradicts the requirements: 7; question copies the passage: 2; answer_span is not a verbatim quote of the seed: 2; no key facts: 1; duplicate (embedding similarity): 1 (`03_evals/generation_stats.json`).

**Fact-sheet audit:** 4/25 planted facts fully covered by the eval set (60% reached); key-fact agreement 23/23 (`03_evals/audit.json`).

**Noise floor:** 0 of 24 dev cases flipped on an uncached rerun of agent v0 (flipped: none) (`noise_floor.json`).

**LLM repair / fallback rate by stage:** judge: 0 retried and 0 fell back of 97 calls; runner: 0 retried and 0 fell back of 84 calls (`trace.jsonl`).

**Citation repairs by the runner (baseline, dev+test):** 8 in cases ['hr-A05', 'hr-M02', 'hr-M03', 'hr-M06', 'hr-O07']: a citation whose quote was verbatim in exactly one retrieved chunk got its chunk id corrected (`05_baseline/citation_repairs.json`).


## 9. Cost and time

| stage | wall s | LLM calls | cache hits | live LLM s | model swaps | fallbacks | min free RAM GB |
|---|---|---|---|---|---|---|---|
| optimize | 239.0 | 181 | 115 | 230.0 | 3 | 0 | 4.7 |

Tokens recorded in `trace.jsonl` (cached calls count 0): 134092 in, 7498 out over 181 calls. Agent calls ran locally (no per-token price).

_Sources: `timing.json`, `trace.jsonl`._


## 10. Findings, stated plainly

**Patches.** 0 patch(es) accepted across 2 cycle(s). The gate accepts a patch only if its net gain on dev exceeds the noise floor (0) AND it causes at most one regression AND its fixes hold on an uncached confirmation rerun. 2 candidate(s) were rejected: iteration 1 prompt_defect/citation_format (net gain 0 does not exceed the noise floor 0); iteration 2 prompt_defect/scope (net gain 0 does not exceed the noise floor 0).

**Dev gain versus test.** No patch was shipped, so the shipped agent is the baseline and there is no dev-to-test comparison.

**Prompt (text) patches.** 4 distinct text patch(es) were offered (templates filled from the requirements, with the critic LLM only as a fallback); 2 was/were tried (prompt_defect/citation_format, prompt_defect/scope); 2 were never reached because the ranking puts patches that target more high-confidence failures first (prompt_defect/citation_rules, hallucination/grounding_rules). See the ablation (if present) for their effect when applied alone.

**Failures decided only by the layer-2 judge.** Every deterministic check passed (format, status, key facts, citations, tools) and the case failed only because the judge model called a claim unsupported: hr-M04 (dev): nothing says confidentiality requirements for former employees specifically, but it does say for all employees, including former employees, for 2 years after em; hr-A13 (test): the evidence '3.2 Employees must provide detailed information about the source, value, and nature of any gift exce' does not negate this. These are suspected judge false positives (a known weakness of an 8B judge). The judge is frozen during optimisation, so they were not tuned away.


## 11. Ablation and hand-written analysis notes (analysis only)

**Analysis only, NOT part of the factory run:** each patch applied once, alone, to agent v0 of this run, dev split only, no gate and no confirmation (`scripts/p7_ablation.py`).

| patch | dev (before -> after) | fixed | regressed |
|---|---|---|---|
| prompt_defect/scope | 21/24 -> 21/24 | - | - |

_Source: `ablation/*.json`._

**Hand-written analysis notes for this folder (not generated by the factory).**

- The two template patches that were tried, `citation_format` and `scope`, were written deterministically from the requirements and each netted 0 against a noise floor of 0, so neither was accepted. The `scope` candidate scored 5/8 on test; it was rejected and reverted, so the shipped agent is v0 (6/8).
- hr-O07 (a must-refuse question that is answered) fails at every iteration; the ablation of `scope` alone also left it failing.
- `few_shot_format` was not run in the ablation (skipped for time and memory).


## 12. Claims this report does not make

- The test split has 8 cases (dev 24), so a single case moves the test score by 12 points; small differences are not claims.
- Eval questions were generated from the same corpus the agent retrieves from, so this measures grounding and refusal behaviour on those documents, not real-world question coverage.
- The pass rate is not a guarantee: the judge is an 8B local model whose accuracy is limited by the canary table above, and verdicts of low-confidence types are flagged, not corrected.
- The noise floor comes from a single uncached rerun, not from many.
- A rejected patch is not proof that its idea is wrong: it did not clear the gate on this eval set and model.
- Nothing here shows the agent works for documents or questions unlike the ones in this run.
