"""The reporter (spec §7): ``05_final/report.md`` and ``05_final/scorecard.md``, generated ONLY from run artifacts.

Every number printed here is read from a file in the run folder (the file is named next to it), or is computed in this
module from such files (a difference, a count, a classification by ``optimizer.classify``). Nothing is typed in by hand
and nothing is specific to a demo: the "findings" are derived from the artifacts, so a run on any brief gets the same
kind of plain statements. The test split is read from its files by path, after the optimizer has finished.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from forgeai.evals.build import load_eval_set
from forgeai.evals.models import EvalCase
from forgeai.judge.models import CaseScore
from forgeai.optimizer.classify import CATEGORIES, Failure, classify

TEXT_PATCHES = {"gap_refusal", "snapshot_dates", "ambiguity_policy", "citation_format", "scope", "grounding_rules", "refusal_policy", "tool_policy",
                "output_contract", "citation_rules", "few_shot_format"}


# ---- reading --------------------------------------------------------------------------------------------------------


def _json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    except (OSError, ValueError):
        return []


def _scores(path: Path) -> dict[str, CaseScore]:
    return {s["case_id"]: CaseScore.model_validate(s) for s in _jsonl(path)}


def _ci(rate: dict[str, Any] | None) -> str:
    if not rate:
        return "n/a"
    lo, hi = rate["wilson95"]
    return f"{rate['passes']}/{rate['n']} ({rate['rate'] * 100:.0f}%, 95% CI {lo * 100:.0f}-{hi * 100:.0f}%)"


def _pct(x: dict[str, Any] | None, key: str = "rate") -> str:
    return "n/a" if not x or x.get(key) is None else f"{x[key] * 100:.0f}%"


def _table(header: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in row) + " |" for row in rows]
    return "\n".join(out)


class Run:
    """Everything the report reads, loaded once."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.summary = _json(root / "04_iterations" / "summary.json", {"iterations": [], "stop_reason": "the optimizer did not run", "noise_floor": None})
        self.iterations: list[dict[str, Any]] = self.summary["iterations"]
        self.cases: dict[str, EvalCase] = {c.id: c for c in load_eval_set(root / "03_evals" / "eval_set.jsonl")}
        self.accepted = [i["iteration"] for i in self.iterations if i["accepted"]]
        self.shipped = self.accepted[-1] if self.accepted else 0
        self.reqs = yaml.safe_load((root / "00_intake" / "requirements.yaml").read_text(encoding="utf-8"))

    def dev_dir(self, n: int) -> Path:
        return self.root / "05_baseline" / "dev" if n == 0 else self.root / "04_iterations" / f"iter_{n}" / "dev"

    def test_dir(self, n: int) -> Path:
        base = self.root / "05_baseline" / "sealed"
        return base if n == 0 else base / f"iter_{n}"

    def card(self, split: str, n: int) -> dict[str, Any] | None:
        return _json(self.dev_dir(n) / "scorecard.json") if split == "dev" else _json(self.test_dir(n) / "test_scorecard.json")

    def scores(self, split: str, n: int) -> dict[str, CaseScore]:
        return _scores(self.dev_dir(n) / "case_scores.jsonl") if split == "dev" else _scores(self.test_dir(n) / "test_case_scores.jsonl")

    def answers(self, split: str, n: int) -> dict[str, dict[str, Any]]:
        path = self.dev_dir(n) / "answers.jsonl" if split == "dev" else self.test_dir(n) / "test_answers.jsonl"
        return {a["case_id"]: a for a in _jsonl(path)}

    def failures(self, split: str, n: int) -> list[Failure]:
        return [classify(self.cases[cid], s) for cid, s in self.scores(split, n).items() if not s.passed and cid in self.cases]

    def change(self, n: int) -> dict[str, Any]:
        return _json(self.root / "04_iterations" / f"iter_{n}" / "change.json", {})


# ---- sections -------------------------------------------------------------------------------------------------------


def _headline(r: Run) -> str:
    d0, t0, dn, tn = r.card("dev", 0), r.card("test", 0), r.card("dev", r.shipped), r.card("test", r.shipped)
    which = "the baseline agent v0 (no patch was accepted)" if not r.accepted else f"the agent after iteration {r.shipped} (the last accepted patch)"
    lines = [f"**Shipped agent:** {which}, `05_final/agent.yaml`.", "",
             _table(["", "dev (the optimizer saw it)", "test (sealed from the optimizer)"],
                    [["baseline v0", _ci(d0 and d0["pass_rate"]), _ci(t0 and t0["pass_rate"])],
                     ["shipped agent", _ci(dn and dn["pass_rate"]), _ci(tn and tn["pass_rate"])]]),
             "", f"_Sources: `05_baseline/dev/scorecard.json`, `05_baseline/sealed/test_scorecard.json`"
             + (f", `04_iterations/iter_{r.shipped}/dev/scorecard.json`, `05_baseline/sealed/iter_{r.shipped}/test_scorecard.json`" if r.shipped else "") + "._", ""]
    n_test = (t0 or {}).get("pass_rate", {}).get("n") or 0
    if n_test:
        lines.append(f"**Read these with the intervals:** the test split has {n_test} cases, so one case moves the test score by {100 / n_test:.0f} points and the "
                     "95% intervals are wide. A difference smaller than the interval is not evidence of a change.")
    return "\n".join(lines)


def _metrics_rows(r: Run) -> list[list[Any]]:
    rows = []
    for n in [0, *[i["iteration"] for i in r.iterations]]:
        d, t = r.card("dev", n), r.card("test", n)
        it = next((i for i in r.iterations if i["iteration"] == n), None)
        rows.append([n, "baseline v0" if n == 0 else f"{it['patch']}", "-" if n == 0 else it["status"],
                     _pct(d and d["pass_rate"]), _pct(t and t["pass_rate"]), _pct(d and d.get("groundedness")),
                     _pct(d and d.get("key_fact_recall")), _pct(d and d.get("citation_validity")), _pct(d and d.get("retrieval_hit_at_k")),
                     _pct(d and d.get("refusal"), "recall"), _pct(d and d.get("refusal"), "precision")])
    return rows


def _per_iteration(r: Run) -> str:
    header = ["iter", "patch", "status", "dev pass", "test pass", "grounded (dev)", "key-fact recall", "citation valid", "retrieval hit@k", "refusal recall", "refusal precision"]
    return (_table(header, _metrics_rows(r)) + "\n\n_Sources: `05_baseline/dev/scorecard.json`, `04_iterations/iter_N/dev/scorecard.json`, "
            "`05_baseline/sealed/**/test_scorecard.json`, `04_iterations/summary.json`. Rejected iterations show the CANDIDATE's scores; they were reverted and not shipped._")


def _failure_matrix(r: Run) -> str:
    ns = [0, *[i["iteration"] for i in r.iterations]]
    out = []
    for split in ("dev", "test"):
        counts = {n: Counter(f.category for f in r.failures(split, n)) for n in ns}
        rows = [[c, *[counts[n].get(c, 0) for n in ns]] for c in CATEGORIES]
        rows.append(["total failing", *[sum(counts[n].values()) for n in ns]])
        out.append(f"**{split}**\n\n" + _table(["category", *[f"iter {n}" for n in ns]], rows))
    return "\n\n".join(out) + "\n\n_Categories come from the deterministic classifier (`optimizer/classify.py`, spec §6.5) applied to `case_scores.jsonl` of each iteration._"


def _patch_section(r: Run) -> str:
    if not r.iterations:
        return f"No optimizer cycle ran. {r.summary['stop_reason']}."
    rows = []
    for it in r.iterations:
        ch = r.change(it["iteration"])
        src = next((c.get("draft_source") for c in ch.get("candidates", []) if c["status"] == "chosen" and c.get("draft_source")), "numeric patch")
        rows.append([it["iteration"], it["patch"], src, it["status"], f"{it['dev_before']['passes']}->{it['dev_after']['passes']}/{it['dev_after']['n']}",
                     ", ".join(it["fixed"]) or "-", ", ".join(it["regressed"]) or "-", it["gate"]])
    acc = len(r.accepted)
    head = (f"**{acc} patch(es) accepted across {len(r.iterations)} cycle(s).** Noise floor: {r.summary['noise_floor']} case(s) "
            f"(`noise_floor.json`, measured from one uncached rerun of agent v0 on dev). Stop reason: {r.summary['stop_reason']}.\n\n")
    reasons = Counter("gate: net gain did not exceed the noise floor" if "noise floor" in i["gate"] and not i["accepted"] else
                      ("gate: more than one regression" if "regressed" in i["gate"] and not i["accepted"] else ("accepted" if i["accepted"] else "other: " + i["gate"]))
                      for i in r.iterations)
    return (head + _table(["iter", "patch", "written by", "status", "dev passes", "fixed", "regressed", "gate decision"], rows)
            + "\n\nRejection reasons: " + "; ".join(f"{k}: {v}" for k, v in reasons.items()) + ".\n\n_Sources: `04_iterations/summary.json`, `04_iterations/iter_N/change.json`, `04_iterations/iter_N/candidates.json`._")


def _still_failing(r: Run) -> str:
    fixes = {"retrieval_miss": "the gold chunk was not retrieved: needs a stronger retriever (for example a reranker) or a document change; outside the patch library",
             "prompt_defect": "the agent had the evidence but the answer lacks a required fact, citation or tool result: a prompt or model-capability limit",
             "hallucination": "an answer states something the passages do not support (or answers a must-refuse question): stricter grounding or a stronger model",
             "wrong_refusal": "the agent refused although the passages were retrieved: refusal policy or retrieval threshold"}
    parts = []
    for split in ("dev", "test"):
        fs = r.failures(split, r.shipped)
        rows = []
        for f in fs:
            c = r.cases[f.case_id]
            flag = " (low-confidence judge verdict)" if f.low_confidence else ""
            rows.append([f.case_id, c.type, f.category + flag, f.section or "-", c.question[:110], f.reason[:150], fixes[f.category]])
        parts.append(f"**{split}: {len(fs)} failing case(s) of the shipped agent**\n\n" + (_table(["case", "type", "category", "section", "question", "diagnosis", "what would fix it"], rows) if rows else "none"))
    return "\n\n".join(parts) + "\n\n_Sources: `case_scores.jsonl` of the shipped iteration (dev and sealed test) and `03_evals/eval_set.jsonl`._"


def _gaps(r: Run) -> str:
    gaps = r.reqs.get("gaps") or []
    if not gaps:
        return "The groundability guard found no gap."
    agent = yaml.safe_load((r.root / ("05_final/agent.yaml" if (r.root / "05_final/agent.yaml").is_file() else "02_agent/agent.v0.yaml")).read_text(encoding="utf-8"))
    policy = ((agent.get("prompt_sections") or {}).get("refusal_policy") or "")
    refused = [c for c in r.cases.values() if c.expected_status == "refused"]
    final = {**r.scores("dev", r.shipped), **r.scores("test", r.shipped)}
    ok = sum(1 for c in refused if c.id in final and final[c.id].passed)
    rows = [[g["id"], g["kind"], g.get("aspect") or g["description"][:90], g["recommended_action"], "yes" if g.get("redirect") and g["redirect"][:30] in policy else "no"] for g in gaps]
    return (_table(["gap", "kind", "unsupported part", "action", "redirect written into the refusal policy"], rows)
            + f"\n\nMust-refuse eval cases passed by the shipped agent (dev+test): {ok}/{len([c for c in refused if c.id in final])}."
            + "\n\n_Sources: `00_intake/requirements.yaml`, `01_guard/gaps.md`, the agent file, `case_scores.jsonl`._")


def _tools(r: Run) -> str:
    sel = _json(r.root / "02_agent" / "tool_selection.json", {})
    rows = [[t["tool"], "attached", t.get("requirement_id", "-"), t.get("justification", t.get("reason", ""))[:140]] for t in sel.get("attached", [])]
    rows += [[t["tool"], "rejected", t.get("requirement_id", "-"), t.get("reason", "")[:140]] for t in sel.get("rejected", [])]
    rows += [[t, "not attached", "-", "no requirement needs it"] for t in sel.get("unattached_tools", [])]
    return (_table(["tool", "decision", "requirement", "why"], rows) if rows else "No tool decision was recorded.") + "\n\n_Source: `02_agent/tool_selection.json`._"


def _trust(r: Run) -> str:
    out = []
    can = _json(r.root / "canaries.json") or _json(r.root.parent / "canaries.json") or _json(r.root.parent / "canaries" / "canaries.json") or _json(r.root / "canaries" / "canaries.json")
    if can:
        ch = can["choice"]
        out.append(f"**Judge canaries:** chosen judge `{ch['chosen']}`, layer-2 macro accuracy {ch['ranking'][0]['layer2_macro_accuracy']} over {can['canary_count']} canaries "
                   f"({can['golds']} gold answers); minimum accepted {ch['minimum']}; types the judge cannot be trusted on (flagged low-confidence): {can['low_confidence_types'] or 'none'}.")
    else:
        out.append("**Judge canaries:** no `canaries.json` was found for this run.")
    dis = _jsonl(r.root / "05_baseline" / "dev" / "judge_disagreements.jsonl")
    n_dev = len(r.scores("dev", 0))
    kinds = Counter(d["kind"] for d in dis)
    out.append(f"**Layer-1 / layer-2 disagreements (baseline, dev):** {len(dis)} across {len({d['case_id'] for d in dis})} of {n_dev} cases; by kind: {dict(kinds) or 'none'} (`judge_disagreements.jsonl`).")
    stats = _json(r.root / "03_evals" / "generation_stats.json", {})
    if stats:
        out.append(f"**Eval set:** {stats['valid_cases']} valid cases (floor {stats['floor']}, met: {stats['floor_met']}); {stats['candidates_attempted']} candidates attempted, "
                   f"rejection rate {stats['rejection_rate']}; split {stats['split']}; requirement coverage {stats['coverage']['covered']}/{stats['coverage']['items']}. "
                   "Rejections by reason: " + "; ".join(f"{k}: {v}" for k, v in sorted(stats["rejections_by_reason"].items(), key=lambda kv: -kv[1])) + " (`03_evals/generation_stats.json`).")
    audit = _json(r.root / "03_evals" / "audit.json")
    if audit:
        out.append(f"**Fact-sheet audit:** {audit['coverage']['fully_covered']}/{audit['coverage']['planted_facts']} planted facts fully covered by the eval set "
                   f"({audit['coverage']['fraction_reached']:.0%} reached); key-fact agreement {audit['key_fact_agreement']['agree']}/{audit['key_fact_agreement']['checked']} (`03_evals/audit.json`).")
    else:
        out.append("**Fact-sheet audit:** not applicable (no hidden fact sheet exists for this corpus).")
    nf = _json(r.root / "noise_floor.json")
    if nf:
        out.append(f"**Noise floor:** {nf['noise_floor']} of {nf['dev_cases']} dev cases flipped on an uncached rerun of agent v0 (flipped: {nf['flipped_cases'] or 'none'}) (`noise_floor.json`).")
    trace = _jsonl(r.root / "trace.jsonl")
    calls = [t for t in trace if "role" in t]
    if calls:
        by_stage = Counter(t["role"].split(".")[0] for t in calls)
        fb = Counter(t["role"].split(".")[0] for t in calls if t.get("fallback_used"))
        rt = Counter(t["role"].split(".")[0] for t in calls if t.get("retries"))
        out.append("**LLM repair / fallback rate by stage:** " + "; ".join(f"{s}: {rt.get(s, 0)} retried and {fb.get(s, 0)} fell back of {n} calls" for s, n in sorted(by_stage.items())) + " (`trace.jsonl`).")
    rep = _json(r.root / "05_baseline" / "citation_repairs.json")
    if rep:
        out.append(f"**Citation repairs by the runner (baseline, dev+test):** {rep['count']} in cases {sorted(rep['repairs'])}: a citation whose quote was verbatim in exactly one retrieved chunk got its chunk id corrected (`05_baseline/citation_repairs.json`).")
    return "\n\n".join(out)


def _cost(r: Run) -> str:
    t = _json(r.root / "timing.json", {})
    rows = [[s, v["wall_seconds"], v.get("llm_calls", "-"), v.get("cache_hits", "-"), v.get("live_llm_seconds", "-"), v.get("model_swaps", "-"),
             v.get("fallbacks", "-"), v.get("ram", {}).get("min_free_ram_gb", "-")] for s, v in t.items()]
    calls = [x for x in _jsonl(r.root / "trace.jsonl") if "role" in x]
    tin, tout = sum(x.get("tokens_in", 0) for x in calls), sum(x.get("tokens_out", 0) for x in calls)
    return ((_table(["stage", "wall s", "LLM calls", "cache hits", "live LLM s", "model swaps", "fallbacks", "min free RAM GB"], rows) if rows else "No timing recorded.")
            + f"\n\nTokens recorded in `trace.jsonl` (cached calls count 0): {tin} in, {tout} out over {len(calls)} calls. Agent calls ran locally (no per-token price).\n\n_Sources: `timing.json`, `trace.jsonl`._")


# ---- derived findings -----------------------------------------------------------------------------------------------


def _is_judge_only(s: CaseScore) -> bool:
    l1 = s.layer1
    return (not s.passed and l1.contract_valid and l1.status_ok and all(f.matched for f in l1.facts) and not l1.citation_issues and l1.source_ok is not False
            and l1.tool_ok is not False and s.layer2.unsupported > 0)


def _findings(r: Run) -> str:
    out: list[str] = []
    its = r.iterations
    # 1. how many patches, and why
    if its:
        gate = [i for i in its if not i["accepted"]]
        out.append(f"**Patches.** {len(r.accepted)} patch(es) accepted across {len(its)} cycle(s). The gate accepts a patch only if its net gain on dev "
                   f"exceeds the noise floor ({r.summary['noise_floor']}) AND it causes at most one regression AND its fixes hold on an uncached confirmation rerun. "
                   + (f"{len(gate)} candidate(s) were rejected: " + "; ".join(f"iteration {i['iteration']} {i['patch']} ({i['gate']})" for i in gate) + "." if gate else ""))
    else:
        out.append("**Patches.** The optimizer ran no cycle: " + r.summary["stop_reason"] + ".")
    # 2. dev gain vs test
    if r.shipped:
        d0, dn, t0, tn = r.card("dev", 0)["pass_rate"], r.card("dev", r.shipped)["pass_rate"], r.card("test", 0)["pass_rate"], r.card("test", r.shipped)["pass_rate"]
        overlap = not (tn["wilson95"][0] > t0["wilson95"][1] or tn["wilson95"][1] < t0["wilson95"][0])
        out.append(f"**Dev gain versus test.** Dev went {d0['passes']}/{d0['n']} -> {dn['passes']}/{dn['n']} (a change the optimizer selected on); test went "
                   f"{t0['passes']}/{t0['n']} -> {tn['passes']}/{tn['n']}. "
                   + ("The test intervals overlap, so the test change is indistinguishable from noise at n=" + str(tn["n"]) + "." if overlap else "The test intervals do not overlap.")
                   + (" The dev gain did NOT carry to the test split." if tn["passes"] <= t0["passes"] and dn["passes"] > d0["passes"] else ""))
    else:
        out.append("**Dev gain versus test.** No patch was shipped, so the shipped agent is the baseline and there is no dev-to-test comparison.")
    # 3. text patches
    offered: dict[str, dict[str, Any]] = {}
    for it in its:
        for c in r.change(it["iteration"]).get("candidates", []):
            name = c["patch"].split("/", 1)[1].split("=")[0]
            if name in TEXT_PATCHES:
                offered[c["patch"]] = c
    chosen = [i for i in its if i["patch"].split("/", 1)[1] in TEXT_PATCHES]
    if offered:
        unreached = [p for p, c in offered.items() if c["status"].startswith("not reached")]
        out.append(f"**Prompt (text) patches.** {len(offered)} distinct text patch(es) were offered (templates filled from the requirements, with the critic LLM only as a fallback); "
                   f"{len(chosen)} was/were tried ({', '.join(i['patch'] for i in chosen) or 'none'}); {len(unreached)} were never reached because the ranking puts patches that "
                   "target more high-confidence failures first" + (f" ({', '.join(unreached[:6])})" if unreached else "") + ". See the ablation (if present) for their effect when applied alone.")
    # 4. snapshot date present in context but missing in answer
    missing_date = []
    for split in ("dev", "test"):
        ans = r.answers(split, r.shipped)
        for f in r.failures(split, r.shipped):
            if "snapshot_date" in f.tags and f.case_id in ans:
                facts = [kf.text for kf in r.cases[f.case_id].key_facts if kf.kind == "snapshot_date"]
                ctx = " ".join(c.get("text", "") for c in ans[f.case_id].get("retrieved", []))
                if facts and all(fact in ctx for fact in facts):
                    missing_date.append(f.case_id)
    if missing_date:
        out.append(f"**Snapshot date ignored.** In {', '.join(missing_date)} the answer omits the snapshot ('as of') date although that date is present in the retrieved context. "
                   "The date is in front of the model; this is a limit of the agent model following the instruction, not a retrieval or ingestion defect.")
    # 5. judge-only failures
    judge_only = []
    for split in ("dev", "test"):
        for cid, s in r.scores(split, r.shipped).items():
            if _is_judge_only(s):
                judge_only.append((split, cid, [c.missing for c in s.layer2.claims if not c.supported][:2]))
    if judge_only:
        out.append("**Failures decided only by the layer-2 judge.** Every deterministic check passed (format, status, key facts, citations, tools) and the case failed only because the "
                   "judge model called a claim unsupported: " + "; ".join(f"{cid} ({split}): {' / '.join(m)[:160]}" for split, cid, m in judge_only)
                   + ". These are suspected judge false positives (a known weakness of an 8B judge). The judge is frozen during optimisation, so they were not tuned away.")
    # 6. unstable cases
    ns = [0, *[i["iteration"] for i in its]]
    dev_by_iter = {n: {cid: s.passed for cid, s in r.scores("dev", n).items()} for n in ns}
    unstable = []
    for cid in r.scores("dev", 0):
        trail = [dev_by_iter[n].get(cid) for n in ns if cid in dev_by_iter[n]]
        if any(a != b for a, b in zip(trail, trail[1:])):
            unstable.append(f"{cid}: " + "".join("P" if t else "f" for t in trail))
    if unstable:
        out.append("**Borderline cases.** These dev cases changed verdict between iterations (P = pass, f = fail, one letter per iteration 0.."
                   f"{ns[-1]}; rejected candidates are included): {'; '.join(unstable)}. A case that flips back and forth with small retrieval or prompt changes is borderline, so single-case gains are not robust.")
    extra = _ablation_finding(r)
    return "\n\n".join(out + ([extra] if extra else []))


def _ablation(r: Run) -> str:
    files = sorted((r.root / "ablation").glob("*.json")) if (r.root / "ablation").is_dir() else []
    if not files:
        return "No ablation was run for this folder."
    rows = []
    for f in files:
        d = _json(f)
        rows.append([d["patch"], d.get("dev_before", "-") + " -> " + d.get("dev_after", "-") if d.get("result") == "run" else d.get("result", "-"),
                     ", ".join(d.get("fixed", [])) or "-", ", ".join(d.get("regressed", [])) or "-"])
    return ("**Analysis only, NOT part of the factory run:** each patch applied once, alone, to agent v0 of this run, dev split only, no gate and no confirmation "
            "(`scripts/p7_ablation.py`).\n\n" + _table(["patch", "dev (before -> after)", "fixed", "regressed"], rows) + "\n\n_Source: `ablation/*.json`._")


def _ablation_finding(r: Run) -> str:
    rows = [_json(f) for f in sorted((r.root / "ablation").glob("*.json"))] if (r.root / "ablation").is_dir() else []
    useful = [d for d in rows if d and d.get("result") == "run" and d.get("fixed")]
    if not useful:
        return ""
    return ("**Ablation versus the shipped agent.** " + "; ".join(f"{d['patch']} fixed {', '.join(d['fixed'])} when applied alone (regressed: {', '.join(d['regressed']) or 'none'})" for d in useful)
            + ". A patch can therefore work in the ablation and still not be shipped by the loop, because the loop ranks candidates by the high-confidence failures they target "
            "and gates them on net gain over the noise floor.")


def _notes(r: Run) -> str:
    path = r.root / "analysis_notes.md"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def _claims(r: Run) -> str:
    t, d = r.card("test", 0), r.card("dev", 0)
    nt = t["pass_rate"]["n"] if t else 0
    return "\n".join([
        f"- The test split has {nt} cases (dev {d['pass_rate']['n'] if d else 0}), so a single case moves the test score by {100 / max(nt, 1):.0f} points; small differences are not claims.",
        "- Eval questions were generated from the same corpus the agent retrieves from, so this measures grounding and refusal behaviour on those documents, not real-world question coverage.",
        "- The pass rate is not a guarantee: the judge is an 8B local model whose accuracy is limited by the canary table above, and verdicts of low-confidence types are flagged, not corrected.",
        "- The noise floor comes from a single uncached rerun, not from many.",
        "- A rejected patch is not proof that its idea is wrong: it did not clear the gate on this eval set and model.",
        "- Nothing here shows the agent works for documents or questions unlike the ones in this run.",
    ])


def _header(r: Run) -> str:
    req = r.reqs
    brief = (r.root / "00_intake" / "brief.txt")
    man = _json(r.root / "manifest.json", {})
    models = man.get("models", {})
    return "\n".join([f"# {req['agent_name']}: build report", "",
                      f"- Brief: \"{brief.read_text(encoding='utf-8').strip()[:300] if brief.is_file() else 'n/a'}\"",
                      f"- Purpose: {req['purpose'][:200]}", f"- Models (`manifest.json`): {models}",
                      f"- Eval set sha256: `{(man.get('eval_set') or {}).get('sha256', 'n/a')[:16]}...`; judge fingerprint: `{(man.get('judge') or {}).get('sha256', 'n/a')[:16]}...` "
                      "(both frozen before scoring; a change stops the run)", "", ""])


def build_report(root: Path) -> tuple[str, str]:
    """(report.md, scorecard.md) for a finished run folder."""
    r = Run(root)
    sections = [("1. Headline", _headline(r)), ("2. Per-iteration scorecard", _per_iteration(r)), ("3. Failure categories per iteration", _failure_matrix(r)),
                ("4. Patches: accepted and rejected, with reasons", _patch_section(r)), ("5. What still fails and why", _still_failing(r)),
                ("6. Groundability gaps and how the agent handles them", _gaps(r)), ("7. Tool selection", _tools(r)), ("8. Trust in the measurements", _trust(r)),
                ("9. Cost and time", _cost(r)), ("10. Findings, stated plainly", _findings(r)), ("11. Ablation and hand-written analysis notes (analysis only)", _ablation(r) + ("\n\n" + _notes(r) if _notes(r) else "")),
                ("12. Claims this report does not make", _claims(r))]
    report = _header(r) + "\n\n".join(f"## {title}\n\n{body}\n" for title, body in sections)
    card = [f"# Scorecard: {r.reqs['agent_name']}", "", _per_iteration(r), ""]
    final_dev = r.card("dev", r.shipped)
    for split, c in (("dev", final_dev), ("test", r.card("test", r.shipped))):
        if c:
            card += [f"## Shipped agent, {split}, by question type", "",
                     _table(["type", "pass"], [[k, _ci(v)] for k, v in sorted(c.get("pass_rate_by_type", {}).items())]), ""]
    return report, "\n".join(card)


def write_report(root: Path) -> Path:
    report, card = build_report(root)
    out = root / "05_final"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report, encoding="utf-8")
    (out / "scorecard.md").write_text(card, encoding="utf-8")
    return out / "report.md"
