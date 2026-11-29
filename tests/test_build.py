"""P8: `forgeai build` runs every stage in order, records each, resumes after the last finished one and stops honestly on a failure."""

from __future__ import annotations

import json
from pathlib import Path

from forgeai.build import STATE, Stage, plan, run_build

NAMES = ["intake", "generate", "evals", "freeze", "canaries", "baseline", "noise", "optimize", "report"]


def go(tmp_path: Path, codes: dict[str, int] | None = None, **kw):  # noqa: ANN201
    seen: list[str] = []

    def fake(stage: Stage, log: Path) -> int:
        seen.append(stage.name)
        return (codes or {}).get(stage.name, 0)

    lines: list[str] = []
    code = run_build(Path("b.txt"), Path("docs"), tmp_path / "run", Path("forgeai.yaml"), non_interactive=True, resume=kw.get("resume", False),
                     run_stage=fake, echo=lines.append, canaries=kw.get("canaries"))
    return code, seen, lines


def test_the_plan_is_the_whole_pipeline_in_order_with_the_options_passed_through(tmp_path) -> None:
    stages = plan(Path("b.txt"), Path("docs"), tmp_path, Path("forgeai.yaml"), None, True, "llama3.1:8b")
    assert [s.name for s in stages] == NAMES
    assert "--non-interactive" in stages[0].argv and stages[-1].argv[:1] == ["report"]
    with_canaries = plan(Path("b.txt"), Path("docs"), tmp_path, Path("forgeai.yaml"), Path("c.json"), False, "x")
    assert "canaries" not in [s.name for s in with_canaries] and "--non-interactive" not in with_canaries[0].argv
    assert ["c.json"] == [s.argv[s.argv.index("--canaries") + 1] for s in with_canaries if s.name == "baseline"]


def test_every_stage_runs_once_and_is_recorded(tmp_path) -> None:
    code, seen, lines = go(tmp_path)
    assert code == 0 and seen == NAMES
    state = json.loads((tmp_path / "run" / STATE).read_text(encoding="utf-8"))
    assert list(state) == NAMES and all(v["done"] and v["exit"] == 0 for v in state.values())
    assert "expected runtime" in lines[0] and "finished" in lines[-1]


def test_a_failed_stage_stops_the_build_and_resume_continues_from_it(tmp_path) -> None:
    code, seen, lines = go(tmp_path, {"baseline": 7})
    assert code == 7 and seen == NAMES[:NAMES.index("baseline") + 1] and "--resume" in lines[-1]
    code2, seen2, _ = go(tmp_path, resume=True)
    assert code2 == 0 and seen2 == NAMES[NAMES.index("baseline"):]  # only the failed stage and what follows


def test_a_second_build_into_the_same_folder_needs_resume(tmp_path) -> None:
    go(tmp_path)
    code, seen, lines = go(tmp_path)
    assert code == 2 and seen == [] and "--resume" in lines[0]


def test_an_uncovered_requirement_item_is_a_warning_not_a_stop(tmp_path) -> None:
    code, seen, lines = go(tmp_path, {"evals": 3})
    assert code == 0 and seen == NAMES and any("warn" in line for line in lines)
