"""P8: the report is generated from run artifacts only; every number traces to a file of the run."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from forgeai.report import build_report

RUN = Path("runs/p7_3_checkpoint/spares_procurement")
pytestmark = pytest.mark.skipif(not (RUN / "04_iterations" / "summary.json").is_file(), reason="the committed demo run folder is missing")


def test_the_headline_numbers_are_the_numbers_in_the_scorecard_files() -> None:
    report, card = build_report(RUN)
    dev0 = json.loads((RUN / "05_baseline/dev/scorecard.json").read_text(encoding="utf-8"))["pass_rate"]
    test1 = json.loads((RUN / "05_baseline/sealed/iter_1/test_scorecard.json").read_text(encoding="utf-8"))["pass_rate"]
    dev1 = json.loads((RUN / "04_iterations/iter_1/dev/scorecard.json").read_text(encoding="utf-8"))["pass_rate"]
    head = report.split("## 2.")[0]
    assert f"{dev0['passes']}/{dev0['n']}" in head and f"{dev1['passes']}/{dev1['n']}" in head and f"{test1['passes']}/{test1['n']}" in head
    lo, hi = test1["wilson95"]
    assert f"95% CI {lo * 100:.0f}-{hi * 100:.0f}%" in head  # the interval is read, not recomputed by hand
    assert "the agent after iteration 1" in head


def test_every_section_of_spec_7_is_present_and_every_source_named_exists() -> None:
    report, card = build_report(RUN)
    for title in ("Headline", "Per-iteration scorecard", "Failure categories per iteration", "Patches", "What still fails and why", "Groundability gaps",
                  "Tool selection", "Trust in the measurements", "Cost and time", "Findings", "Claims this report does not make"):
        assert title in report, title
    sources = [m for line in report.splitlines() if line.startswith("_Source") for m in re.findall(r"`([^`]+)`", line)]
    assert sources
    for s in sources:
        if "*" in s or "N" in s.split("/")[-1][:1] or "iter_N" in s:
            continue
        assert (RUN / s).exists() or (RUN.parent / s).exists() or ("/" not in s and any(RUN.rglob(s))), s  # a bare name: some file of the run has it
    assert "| iter |" in card and "by question type" in card


def test_the_plain_statements_are_derived_from_the_artifacts_not_typed_in() -> None:
    report, _ = build_report(RUN)
    changes = [json.loads((RUN / f"04_iterations/iter_{n}/change.json").read_text(encoding="utf-8")) for n in (1, 2, 3)]
    accepted = sum(c["accepted"] for c in changes)
    assert f"**{accepted} patch(es) accepted across {len(changes)} cycle(s).**" in report
    assert "did NOT carry to the test split" in report  # dev 12->15, test 5->5 in the files
    assert "never reached because the ranking puts patches that target more high-confidence failures first" in report
    assert "Snapshot date ignored" in report  # a snapshot_date key fact missing although the date is in the retrieved chunk
    assert "Failures decided only by the layer-2 judge" in report
    assert "Borderline cases" in report


def test_the_ablation_table_is_labelled_as_analysis_and_read_from_the_run_folder() -> None:
    report, _ = build_report(RUN)
    assert "NOT part of the factory run" in report and "hallucination/gap_refusal | 12/20 -> 12/20 | sp-O08 | sp-T01" in report


def test_a_run_without_an_optimizer_still_reports(tmp_path) -> None:
    import shutil

    keep = ["00_intake", "01_guard", "02_agent", "03_evals", "05_baseline"]
    for name in keep:
        shutil.copytree(RUN / name, tmp_path / name)
    shutil.copy(RUN / "manifest.json", tmp_path / "manifest.json")
    report, _ = build_report(tmp_path)
    assert "no patch was accepted" in report and "No optimizer cycle ran" in report
