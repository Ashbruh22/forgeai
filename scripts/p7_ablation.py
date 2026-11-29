"""ANALYSIS ONLY (P7.2), not part of the factory run: apply each new patch once, alone, to agent v0 and run the DEV split.

Usage: python scripts/p7_ablation.py RUN_DIR CANARIES_JSON PATCH_ID [PATCH_ID ...]
RUN_DIR is a demo folder with a frozen eval set, a baseline in 05_baseline/ and agent v0 in 02_agent/. Nothing here goes
through the loop: no gate, no confirmation rerun, no test split, no change to any agent file. The text of a prompt patch is
drafted by the critic and checked by the guard exactly as in the loop; the result is dev fixed/regressed against the baseline
and is written to RUN_DIR/ablation/<patch>.json (and the drafted agent next to it).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from forgeai.config import load_config
from forgeai.embeddings import SentenceTransformerEmbedder
from forgeai.evals.build import load_eval_set
from forgeai.iterate import DevEvaluator, Ruler, check_frozen, leakage_check_for
from forgeai.judge import store
from forgeai.llm import LLMClient, set_client
from forgeai.optimizer.classify import PROMPT_DEFECT, Failure, classify_all
from forgeai.optimizer.gate import acceptance_gate
from forgeai.optimizer.loop import DevResult, choose_patch, write_agent
from forgeai.optimizer.patches import candidates
from forgeai.cli import _optimizer_context, preflight
from forgeai.runner.agent_def import load_agent


def main(run: Path, canaries: Path, patch_ids: list[str]) -> None:
    config, vocabulary, context = _optimizer_context(run, Path("forgeai.yaml"))
    low = json.loads(canaries.read_text(encoding="utf-8"))["low_confidence_types"]
    preflight(config, run)
    check_frozen(run, config)
    embedder = SentenceTransformerEmbedder(config.embedding_model, config.embedding_revision)
    set_client(LLMClient(config, trace_path=run / "trace_ablation.jsonl"))
    dev = {c.id: c for c in load_eval_set(run / "03_evals" / "eval_set.jsonl") if c.split == "dev"}
    agent0_path = run / "02_agent" / "agent.v0.yaml"
    agent0 = load_agent(agent0_path)
    corpus_dir = agent0.corpus_dir(agent0_path.parent)
    scores = {s.case_id: s for s in store.read_dev_scores(run)}
    failures = classify_all(dev, scores)
    baseline = {cid: s.passed for cid, s in scores.items()}
    ruler = Ruler(run, config, embedder, low, progress=lambda line: print(line, flush=True))
    evaluator = DevEvaluator(ruler, list(dev.values()))
    out_dir = run / "ablation"
    for patch_id in patch_ids:
        category = patch_id.split("/")[0]
        offered = [p for p in candidates(category, agent0, failures, [c.question for c in dev.values()]) if p.id == patch_id]
        forced = False
        if not offered and patch_id.endswith("few_shot_format"):  # no contract failure at baseline: offer it anyway, to test the format example itself
            probe = [Failure("-", PROMPT_DEFECT, "output_contract", "", tags=("contract_invalid",))]
            offered = [p for p in candidates(category, agent0, probe, []) if p.id == patch_id]
            forced = True
        record: dict = {"patch": patch_id, "demo": run.name, "analysis_only": True, "forced_offering": forced,
                        "targets_in_baseline": sorted(f.case_id for f in failures if f.category == category)}
        if not offered:
            record["result"] = "not offered: no failure of this demo calls for it"
        else:
            patch, candidate, _, log, drafts = choose_patch(agent0, [(category, offered[0])], failures, dev, config, vocabulary, set(),
                                                           leakage_check_for(embedder, [c.question for c in dev.values()]), context=context)
            record["candidate_log"] = log
            record["rejected_drafts"] = drafts
            if candidate is None:
                record["result"] = "not run: " + log[0]["status"]
            else:
                result: DevResult = evaluator.dev(candidate, 0)
                gate = acceptance_gate(baseline, result.passed, 0)
                record.update({"patch_ops": patch.ops, "dev_before": f"{sum(baseline.values())}/{len(baseline)}",
                               "dev_after": f"{sum(result.passed.values())}/{len(result.passed)}", "fixed": gate.fixed, "regressed": gate.regressed,
                               "citation_repairs": sum(len(v) for v in result.repairs.values()), "result": "run"})
                write_agent(candidate, out_dir / patch_id.replace("/", "__"), corpus_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{patch_id.replace('/', '__')}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in record.items() if k not in ("candidate_log", "rejected_drafts", "patch_ops")}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
