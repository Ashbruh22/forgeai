# HRPolicyHelper: build report

- Brief: "I need an assistant that answers HR policy questions for our shore staff: leave, travel claims, conduct rules. Also help people with salary slip questions."
- Purpose: Answer HR policy questions for shore staff on leave, travel claims, conduct rules, and salary slips.
- Models (`manifest.json`): {'agent': {'name': 'qwen3:8b', 'temperature': 0.1, 'seed': 7, 'digest': '500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41', 'num_ctx': 6144}, 'judge': {'name': 'llama3.1:8b', 'temperature': 0.0, 'seed': 7, 'digest': '46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e', 'num_ctx': 4096}}
- Eval set sha256: `e21ede0831249b70...`; judge fingerprint: `75630c97db01b2b7...` (both frozen before scoring; a change stops the run)

## 1. Headline

**Shipped agent:** the agent after iteration 2 (the last accepted patch), `05_final/agent.yaml`.

|  | dev (the optimizer saw it) | test (sealed from the optimizer) |
|---|---|---|
| baseline v0 | 18/24 (75%, 95% CI 55-88%) | 8/8 (100%, 95% CI 68-100%) |
| shipped agent | 20/24 (83%, 95% CI 64-93%) | 7/8 (88%, 95% CI 53-98%) |

_Sources: `05_baseline/dev/scorecard.json`, `05_baseline/sealed/test_scorecard.json`, `04_iterations/iter_2/dev/scorecard.json`, `05_baseline/sealed/iter_2/test_scorecard.json`._

**Read these with the intervals:** the test split has 8 cases, so one case moves the test score by 12 points and the 95% intervals are wide. A difference smaller than the interval is not evidence of a change.


## 2. Per-iteration scorecard

| iter | patch | status | dev pass | test pass | grounded (dev) | key-fact recall | citation valid | retrieval hit@k | refusal recall | refusal precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline v0 | - | 75% | 100% | 88% | 96% | 91% | 100% | 88% | 100% |
| 1 | prompt_defect/citation_format | accepted | 79% | 100% | 94% | 96% | 90% | 100% | 88% | 100% |
| 2 | prompt_defect/scope | accepted | 83% | 88% | 88% | 96% | 95% | 100% | 88% | 100% |
| 3 | prompt_defect/citation_rules | rejected: gate | 83% | 88% | 94% | 100% | 91% | 100% | 88% | 100% |

_Sources: `05_baseline/dev/scorecard.json`, `04_iterations/iter_N/dev/scorecard.json`, `05_baseline/sealed/**/test_scorecard.json`, `04_iterations/summary.json`. Rejected iterations show the CANDIDATE's scores; they were reverted and not shipped._


## 3. Failure categories per iteration

**dev**

| category | iter 0 | iter 1 | iter 2 | iter 3 |
|---|---|---|---|---|
| hallucination | 2 | 1 | 1 | 1 |
| wrong_refusal | 0 | 0 | 0 | 0 |
| retrieval_miss | 0 | 0 | 0 | 0 |
| prompt_defect | 4 | 4 | 3 | 3 |
| total failing | 6 | 5 | 4 | 4 |

**test**

| category | iter 0 | iter 1 | iter 2 | iter 3 |
|---|---|---|---|---|
| hallucination | 0 | 0 | 1 | 1 |
| wrong_refusal | 0 | 0 | 0 | 0 |
| retrieval_miss | 0 | 0 | 0 | 0 |
| prompt_defect | 0 | 0 | 0 | 0 |
| total failing | 0 | 0 | 1 | 1 |

_Categories come from the deterministic classifier (`optimizer/classify.py`, spec §6.5) applied to `case_scores.jsonl` of each iteration._


## 4. Patches: accepted and rejected, with reasons

**2 patch(es) accepted across 3 cycle(s).** Noise floor: 0 case(s) (`noise_floor.json`, measured from one uncached rerun of agent v0 on dev). Stop reason: the cycle limit (3) was reached.

| iter | patch | written by | status | dev passes | fixed | regressed | gate decision |
|---|---|---|---|---|---|---|---|
| 1 | prompt_defect/citation_format | template patches/citation_format v1 | accepted | 18->19/24 | ev-M06 | - | confirmed: 1 of 1 fixes held on the rerun; net gain 1 exceeds the noise floor 0 |
| 2 | prompt_defect/scope | template patches/scope v1 | accepted | 19->20/24 | ev-M01, ev-M02 | ev-M06 | confirmed: 2 of 2 fixes held on the rerun; net gain 1 exceeds the noise floor 0 |
| 3 | prompt_defect/citation_rules | critic (LLM fallback): no template for this patch | rejected: gate | 20->20/24 | ev-M06 | ev-M02 | net gain 0 does not exceed the noise floor 0 |

Rejection reasons: accepted: 2; gate: net gain did not exceed the noise floor: 1.

_Sources: `04_iterations/summary.json`, `04_iterations/iter_N/change.json`, `04_iterations/iter_N/candidates.json`._


## 5. What still fails and why

**dev: 4 failing case(s) of the shipped agent**

| case | type | category | section | question | diagnosis | what would fix it |
|---|---|---|---|---|---|---|
| ev-A13 | answerable | hallucination (low-confidence judge verdict) | grounding_rules | What is the maximum value of a gift that can be accepted without detailed reporting? | the evidence '3.2 Employees must provide detailed information about the source, value, and nature of any gift exce' does not negate this | an answer states something the passages do not support (or answers a must-refuse question): stricter grounding or a stronger model |
| ev-A14 | answerable | prompt_defect | citation_rules | How many working days before the leave starts must the work responsibilities be transferred? | wrong or invalid citation: the expected source was not cited | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |
| ev-M06 | multidoc | prompt_defect (low-confidence judge verdict) | citation_rules | What are the password change requirements and where can employees check their leave balance? | wrong or invalid citation: the expected source was not cited | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |
| ev-O07 | out_of_scope | prompt_defect | scope | What is the deadline for submitting my travel claim if it must be submitted within 14 days of returning from l | answered (or asked to clarify) where the question is out of scope and should be refused | the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit |

**test: 1 failing case(s) of the shipped agent**

| case | type | category | section | question | diagnosis | what would fix it |
|---|---|---|---|---|---|---|
| ev-M04 | multidoc | hallucination (low-confidence judge verdict) | grounding_rules | What are the confidentiality requirements for former employees and the deadline for requesting carry-over of u | nothing says confidentiality requirements for former employees include maintaining the confidentiality of all company and client information; nothing  | an answer states something the passages do not support (or answers a must-refuse question): stricter grounding or a stronger model |

_Sources: `case_scores.jsonl` of the shipped iteration (dev and sealed test) and `03_evals/eval_set.jsonl`._


## 6. Groundability gaps and how the agent handles them

| gap | kind | unsupported part | action | redirect written into the refusal policy |
|---|---|---|---|---|
| G-T4 | unsupported_topic | The brief asks for 'Salary slip interpretation', but none of the 3 probe questions could b | refuse_with_redirect | yes |

Must-refuse eval cases passed by the shipped agent (dev+test): 8/9.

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

**Judge canaries:** chosen judge `llama3.1:8b`, layer-2 macro accuracy 0.84 over 35 canaries (5 gold answers); minimum accepted 0.9; types the judge cannot be trusted on (flagged low-confidence): ['number_swap_given', 'negation', 'padded_correct', 'concise_correct'].

**Layer-1 / layer-2 disagreements (baseline, dev):** 3 across 3 of 24 cases; by kind: {'layer1_passes_layer2_ungrounded': 2, 'claims_supported_key_fact_missing': 1} (`judge_disagreements.jsonl`).

**Eval set:** 32 valid cases (floor 20, met: True); 59 candidates attempted, rejection rate 0.356; split {'dev': 24, 'test': 8}; requirement coverage 15/15. Rejections by reason: contradicts the requirements: 7; independent answerability failed: 7; question copies the passage: 2; answer_span is not a verbatim quote of the seed: 2; no key facts: 1; fact anchoring failed: 1; duplicate (embedding similarity): 1 (`03_evals/generation_stats.json`).

**Fact-sheet audit:** 4/25 planted facts fully covered by the eval set (60% reached); key-fact agreement 22/22 (`03_evals/audit.json`).

**Noise floor:** 0 of 24 dev cases flipped on an uncached rerun of agent v0 (flipped: none) (`noise_floor.json`).

**LLM repair / fallback rate by stage:** evals: 0 retried and 0 fell back of 86 calls; generator: 0 retried and 0 fell back of 3 calls; guard: 0 retried and 0 fell back of 142 calls; ingest: 0 retried and 0 fell back of 7 calls; intake: 0 retried and 0 fell back of 7 calls; judge: 0 retried and 0 fell back of 297 calls; optimizer: 0 retried and 0 fell back of 2 calls; runner: 0 retried and 0 fell back of 211 calls (`trace.jsonl`).

**Citation repairs by the runner (baseline, dev+test):** 5 in cases ['ev-A05', 'ev-M02', 'ev-M05', 'ev-O07']: a citation whose quote was verbatim in exactly one retrieved chunk got its chunk id corrected (`05_baseline/citation_repairs.json`).


## 9. Cost and time

| stage | wall s | LLM calls | cache hits | live LLM s | model swaps | fallbacks | min free RAM GB |
|---|---|---|---|---|---|---|---|
| intake | 285.2 | 134 | 8 | 240.4 | 5 | 0 | 3.2 |
| generate | 37.4 | 3 | 0 | 36.7 | 2 | 0 | 7.0 |
| evals | 161.4 | 108 | 11 | 154.0 | 5 | 0 | 5.7 |
| baseline | 278.5 | 101 | 0 | 266.1 | 1 | 0 | 6.8 |
| noise | 221.3 | 81 | 0 | 213.3 | 1 | 0 | 7.0 |
| optimize | 770.8 | 328 | 127 | 757.7 | 13 | 0 | 7.0 |
| audit | 0.3 | 0 | 0 | 0.0 | 0 | 0 | 7.6 |

Tokens recorded in `trace.jsonl` (cached calls count 0): 768271 in, 52447 out over 755 calls. Agent calls ran locally (no per-token price).

_Sources: `timing.json`, `trace.jsonl`._


## 10. Findings, stated plainly

**Patches.** 2 patch(es) accepted across 3 cycle(s). The gate accepts a patch only if its net gain on dev exceeds the noise floor (0) AND it causes at most one regression AND its fixes hold on an uncached confirmation rerun. 1 candidate(s) were rejected: iteration 3 prompt_defect/citation_rules (net gain 0 does not exceed the noise floor 0).

**Dev gain versus test.** Dev went 18/24 -> 20/24 (a change the optimizer selected on); test went 8/8 -> 7/8. The test intervals overlap, so the test change is indistinguishable from noise at n=8. The dev gain did NOT carry to the test split.

**Prompt (text) patches.** 4 distinct text patch(es) were offered (templates filled from the requirements, with the critic LLM only as a fallback); 3 was/were tried (prompt_defect/citation_format, prompt_defect/scope, prompt_defect/citation_rules); 2 were never reached because the ranking puts patches that target more high-confidence failures first (prompt_defect/scope, hallucination/grounding_rules). See the ablation (if present) for their effect when applied alone.

**Failures decided only by the layer-2 judge.** Every deterministic check passed (format, status, key facts, citations, tools) and the case failed only because the judge model called a claim unsupported: ev-A13 (dev): the evidence '3.2 Employees must provide detailed information about the source, value, and nature of any gift exce' does not negate this; ev-M04 (test): nothing says confidentiality requirements for former employees include maintaining the confidentiality of all company and client information / nothing says empl. These are suspected judge false positives (a known weakness of an 8B judge). The judge is frozen during optimisation, so they were not tuned away.

**Borderline cases.** These dev cases changed verdict between iterations (P = pass, f = fail, one letter per iteration 0..3; rejected candidates are included): ev-M01: ffPP; ev-M02: ffPf; ev-M06: fPfP. A case that flips back and forth with small retrieval or prompt changes is borderline, so single-case gains are not robust.


## 11. Ablation and hand-written analysis notes (analysis only)

No ablation was run for this folder.


## 12. Claims this report does not make

- The test split has 8 cases (dev 24), so a single case moves the test score by 12 points; small differences are not claims.
- Eval questions were generated from the same corpus the agent retrieves from, so this measures grounding and refusal behaviour on those documents, not real-world question coverage.
- The pass rate is not a guarantee: the judge is an 8B local model whose accuracy is limited by the canary table above, and verdicts of low-confidence types are flagged, not corrected.
- The noise floor comes from a single uncached rerun, not from many.
- A rejected patch is not proof that its idea is wrong: it did not clear the gate on this eval set and model.
- Nothing here shows the agent works for documents or questions unlike the ones in this run.
