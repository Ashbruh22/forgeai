"""ANALYSIS ONLY (P7.3): run ONE dev case under several agent files and print the answer and the deciding failure reasons.

Usage: python scripts/p7_diag.py RUN_DIR CANARIES_JSON CASE_ID LABEL=AGENT_YAML [LABEL=AGENT_YAML ...]
Single-case runs only (no full dev pass); the response cache applies, so a run that was done before is replayed. Not part of the factory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from forgeai.cli import _optimizer_context, preflight
from forgeai.embeddings import SentenceTransformerEmbedder
from forgeai.evals.build import load_eval_set
from forgeai.iterate import Ruler, check_frozen
from forgeai.llm import LLMClient, set_client
from forgeai.runner.agent_def import load_agent


def main(run: Path, canaries: Path, case_id: str, agents: list[str]) -> None:
    config, _, _ = _optimizer_context(run, Path("forgeai.yaml"))
    low = json.loads(canaries.read_text(encoding="utf-8"))["low_confidence_types"]
    preflight(config, run)
    check_frozen(run, config)
    set_client(LLMClient(config, trace_path=run / "trace_diag.jsonl"))
    embedder = SentenceTransformerEmbedder(config.embedding_model, config.embedding_revision)
    case = next(c for c in load_eval_set(run / "03_evals" / "eval_set.jsonl") if c.id == case_id)
    v0 = load_agent(run / "02_agent" / "agent.v0.yaml")
    ruler = Ruler(run, config, embedder, low, progress=lambda line: None)
    print(f"CASE {case.id} [{case.type}] expected {case.expected_status}: {case.question}")
    print("key facts:", [(f.kind, f.text) for f in case.key_facts], "tools expected:", getattr(case, "tool_expected", None))
    for spec in agents:
        label, path = spec.split("=", 1)
        agent_path = Path(path)
        agent = load_agent(agent_path).model_copy(update={"corpus": v0.corpus})  # a saved agent names the corpus relative to its own folder
        runs, scores = ruler.run(agent, [case], label)
        r, s = runs[case.id], scores[case.id]
        l1 = s.layer1
        print(f"\n=== {label}: {'PASS' if s.passed else 'FAIL'}")
        print("answer:", json.dumps(r.answer.model_dump(mode="json"), ensure_ascii=False)[:700])
        print("retrieved:", [c.chunk_id for c in r.retrieved])
        print("layer1: contract_valid", l1.contract_valid, "| status_ok", l1.status_ok, "| tool_ok", l1.tool_ok, l1.tool_notes, "| source_ok", l1.source_ok,
              "| facts", [(f.fact, f.matched) for f in l1.facts], "| citation_issues", l1.citation_issues)
        print("layer2: unsupported", s.layer2.unsupported, [c.missing for c in s.layer2.claims if not c.supported][:3])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
