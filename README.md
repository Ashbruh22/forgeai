# ForgeAI

ForgeAI is a factory that builds, tests and repairs an AI agent. You give it a **brief** (a few sentences about what the agent is for) and a **folder of documents**. It interviews itself about the brief, checks which parts of the brief the documents can actually support, writes the agent, generates and validates an evaluation set, scores the agent with a layered judge, tries up to three measured fixes, and writes an honest report. Everything runs locally on Ollama; nothing is sent to a cloud service.

The design is in `docs/SPEC.md`, every deviation from it is logged with its date in `docs/DECISIONS.md`, and the conventions are in `CLAUDE.md`.

## What is in a run

```
runs/<run>/
  00_intake/    brief, document inventory, interview questions and answers, requirements.yaml
  01_guard/     groundability coverage per topic, gaps.md (what the documents cannot support)
  02_agent/     agent.v0.yaml (the first agent), tool_selection.json
  03_evals/     the eval set (dev and test), rejected candidates, coverage matrix, generation stats
  05_baseline/  iteration 0: dev scores, and sealed/ (test scores the optimizer cannot read)
  04_iterations/ one folder per optimizer cycle: the patch, the candidates considered, the dev result, the gate decision
  05_final/     agent.yaml (the shipped agent), report.md, scorecard.md
  manifest.json, timing.json, trace.jsonl, build_state.json, build.log
```

## Requirements

- Windows 11 (the project is developed and tested there), Python 3.11, 15 GB RAM, a GPU with 8 GB VRAM (RTX 4060 Laptop class).
- [Ollama](https://ollama.com) with two models: `qwen3:8b` (the agent and the generator) and `llama3.1:8b` (the judge; it must be a different model family from the agent).

## Install

```powershell
cd C:\dev\forgeai
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
ollama pull qwen3:8b
ollama pull llama3.1:8b
```

### Ollama server settings (important)

ForgeAI relies on four Ollama server settings. Setting them is **two steps, and both are required**: (1) set them as user environment variables with `setx`, and (2) **fully quit Ollama from the system tray icon and start it again**. `setx` only affects programs started afterwards, so an Ollama that was already running keeps its old settings. (The first build was run without them; the start-up check caught it.)

| variable | value | why |
|---|---|---|
| `OLLAMA_NUM_PARALLEL` | `1` | one request at a time: reproducible and no VRAM split |
| `OLLAMA_FLASH_ATTENTION` | `1` | smaller KV cache |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | KV cache fits next to the model on 8 GB |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | the agent and judge models swap instead of both half-loading onto the CPU |

```powershell
setx OLLAMA_NUM_PARALLEL 1
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0
setx OLLAMA_MAX_LOADED_MODELS 1
# then right-click the Ollama tray icon, choose Quit, and start Ollama again
```

Every stage reads the server's own start-up log (the preflight check) and prints `wanted X, server has Y` for each variable; a mismatch is shown in the output and recorded in `manifest.json`. If you see a mismatch, the restart did not happen: quit Ollama from the tray and start it again.

## Quickstart: one command

```powershell
forgeai build --brief my_brief.txt --docs my_docs\ --out runs\mine --non-interactive
forgeai chat runs\mine\05_final\agent.yaml
```

`forgeai build` runs, in order: **intake** (ingest the documents, interview, groundability guard) -> **generate** (the agent definition and its tools) -> **evals** (generate and validate the eval set) -> **freeze** (hash the eval set and the judge so neither can change mid-run) -> **canaries** (measure how far the judge can be trusted) -> **baseline** (score agent v0) -> **noise** (the noise floor) -> **optimize** (up to three measured fix cycles) -> **report**.

- `--non-interactive` answers the intake questions itself and labels every answer `ASSUMPTION` in `requirements.yaml`. Without it the build asks you (at most 5 questions).
- Every stage is recorded in `runs\mine\build_state.json` as it finishes. If a stage fails or you stop the build, run **the same command with `--resume`**: finished stages are skipped.
- The build refuses to write into a folder that already holds a build unless you pass `--resume`.
- `--canaries <file>` reuses an earlier `canaries.json` instead of measuring the judge again.
- `--config forgeai.final.yaml` is the same configuration with its own empty LLM cache (`.cache_final`): use it for a fresh, uncached build.

`forgeai chat <agent.yaml>` works with any generated agent: `/sources` shows the retrieved chunks, `/debug` the raw JSON and tool calls, `/reset` clears the history, `/quit` leaves.

## Review-day runbook (unseen brief, unattended)

1. **Close your IDE and your browser, and every other heavy program.** The two 8B models and the embedding model need the GPU and about 12 GB of RAM; a build that is starved of memory slows down or is killed by the operating system.
2. Check the Ollama settings above (start Ollama after setting them). Both models are already pulled; the build needs no internet.
3. Open one PowerShell window in the project folder:

```powershell
cd C:\dev\forgeai
.venv\Scripts\activate
forgeai build --brief reviewer\brief.txt --docs reviewer\docs\ --out runs\review --non-interactive --config forgeai.final.yaml
```

4. Leave it alone. It prints each stage as it starts and finishes (the same text is saved in `runs\review\build.log`). It needs no input.
5. When it prints `forgeai build finished`, read `runs\review\05_final\report.md` and run `forgeai chat runs\review\05_final\agent.yaml`.
6. If it stops: read the last lines, fix the cause (usually Ollama not running), and re-run the same command with `--resume`.

Robustness behaviour you will see: an unreadable file is listed as `skipped` with its reason in `00_intake/doc_inventory.json` and the run continues; if fewer than 20 valid eval cases can be generated the report says the real count instead of padding; a brief item the documents cannot support becomes a gap, and the agent refuses it with a redirect instead of guessing.

**Expected runtime.** The projection written down before the first full builds was about 45 minutes cold for one small corpus (intake about 4 minutes, generate under 1, evals 8 to 9, baseline, noise and optimizer about 30; `docs/DECISIONS.md` section on the P6 timing probe). The measured times of each build are in section 9 of its `report.md` and in its `timing.json`; use those, not this paragraph.

**Exit codes of a stage** (the build prints which stage failed): `2` configuration error, or the run folder already holds a build (use `--resume`); `4` the run folder is locked by another running stage; `5` Ollama is not reachable; `6` the configured judge is not the one the canaries chose; `7` the eval set changed after it was frozen; `8` the judge fingerprint changed after it was frozen; `3` (evals only) a requirement item has no eval case, which the build reports and continues.

## How to read `report.md`

The report is generated from the run's files only (`forgeai report --run <run>` regenerates it); each section names its source files.

1. **Headline.** The shipped agent's dev and **test** pass rate with 95% intervals and case counts. Dev is what the optimizer saw; test was sealed from it. Small splits have wide intervals: one test case is 12 points when the test split has 8 cases. A gain smaller than the interval is not evidence.
2. **Per-iteration scorecard.** Iteration 0 is the baseline agent; each later row is one optimizer cycle and shows the candidate's scores, accepted or not. A rejected row was reverted and is not what shipped.
3. **Failure categories per iteration.** Every failing case is put into one of four categories by a deterministic decision tree: retrieval miss, prompt defect, hallucination, wrong refusal.
4. **Patches.** Which patch was tried, who wrote it (a numeric change, a rule template filled from the requirements, or the LLM critic as a fallback), and the gate's reason. The gate accepts a patch only if its net gain on dev exceeds the noise floor, it causes at most one regression, and its fixes hold on an uncached confirmation rerun.
5. **What still fails and why**, case by case, with what kind of fix it would need (often outside what the factory can patch).
6. **Groundability gaps**: what the brief asked for that the documents cannot support, and how the agent refuses it.
7. **Tool selection**: tools attached with the requirement that justifies each, and the ones left out.
8. **Trust in the measurements**: judge canary accuracy and the types the judge cannot be trusted on, layer-1/layer-2 disagreements, eval-set rejection reasons, the noise floor, the LLM repair rate per stage.
9. **Cost and time** per stage.
10. **Findings, stated plainly**: derived from the files, for example how many patches were accepted and why the others were not, whether a dev gain carried to test, failures only the judge model decided, borderline cases that flip between iterations.
11. **Ablation** (analysis only, present only when the run folder has `ablation/`).
12. **Claims this report does not make.**

## Honest summary of results so far

The two demo runs are the fresh, uncached builds in `runs/final/hr_shore/` (Demo A) and `runs/final/spares_procurement/` (Demo B); each has its own `05_final/report.md`, `scorecard.md` and `agent.yaml`, and its `build.log` is the record of an unattended run. The earlier phase runs, including the ablation analysis, are in `runs/p7_3_checkpoint/`. The blind rehearsal (`data/rehearsal/`) is **not run (time)**: its brief and public-domain documents are prepared, no build was made. In the two fresh builds in `runs/final/` the optimizer accepted 2 patches in 3 cycles in each demo (dev 18/24 -> 20/24 and 10/19 -> 13/19; test 8/8 -> 7/8 and 5/9 -> 6/9, all within noise at n=8 and n=9); in the earlier P7.3 runs it accepted 1 patch in 7 cycles over three demos; the optimizer is a careful gate, not a guarantee of improvement. Known limits, each documented in `docs/DECISIONS.md` section M: the 8B agent model ignores a "state the snapshot date" rule even when the date is in the retrieved text; the frozen 8B judge sometimes calls a correct answer unsupported (for example for an added unit word); borderline cases flip with small retrieval changes; the eval sets are small, so intervals are wide.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest              # offline: 496 tests, no model needed
.venv\Scripts\python.exe -m pytest -m live      # needs Ollama and both models: 36 tests
```

Tests that need Ollama are marked `live` and are skipped loudly, never silently passed.

## Layout

`forgeai/` is the domain-free factory (ingest, intake, guard, generator, evals, judge, optimizer, runner, report, build); a test enforces that it contains no demo-specific logic. `data/` holds the demos' briefs, documents and the synthesis prompts, and `data/rehearsal/` the blind-rehearsal brief and public-domain documents. **The blind rehearsal was dropped for time and has not been run** (there is no `runs/rehearsal/`). `runs/` holds the committed outputs of every phase, `scripts/` analysis helpers (not part of the factory), `docs/` the spec and the decisions log.
