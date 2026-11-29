"""``forgeai build``: one unattended command from a brief and a folder of documents to a tested agent and its report.

The stages are the same commands a person runs one by one (intake, generate, evals, freeze, canaries, baseline, noise,
optimize, report). Each runs in its own process, so memory is released between stages, and each is recorded in
``build_state.json`` as it finishes: ``--resume`` skips the stages that are done and continues after the last one.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

STATE = "build_state.json"
OK_EXIT = {"evals": {0, 3}}  # exit 3 = a requirement item has no eval case: reported, not fatal for an unattended run
EXPECTED = "an estimate of 30 to 60 minutes for a small corpus on an 8 GB GPU with cold caches (generation, evals and the optimizer cycles dominate); the first cold builds in runs/final measure it"


@dataclass(frozen=True)
class Stage:
    name: str
    argv: list[str]


def plan(brief: Path, docs: Path, out: Path, config: Path, canaries: Path | None, non_interactive: bool, judge: str) -> list[Stage]:
    cfg = ["--config", str(config)]
    canary_file = canaries or out / "canaries" / "canaries.json"
    intake = ["intake", "--brief", str(brief), "--docs", str(docs), "--out", str(out), *cfg] + (["--non-interactive"] if non_interactive else [])
    stages = [Stage("intake", intake),
              Stage("generate", ["generate", "--run", str(out), "--docs", str(docs), *cfg]),
              Stage("evals", ["evals", "--run", str(out), "--docs", str(docs), *cfg]),
              Stage("freeze", ["freeze", "--run", str(out), *cfg])]
    if canaries is None:  # measure the judge on this run's own eval set
        stages.append(Stage("canaries", ["canaries", "--run", str(out), "--out", str(out / "canaries"), "--judges", judge, *cfg]))
    stages += [Stage("baseline", ["baseline", "--run", str(out), "--out", str(out), "--canaries", str(canary_file), *cfg]),
               Stage("noise", ["noise", "--run", str(out), "--canaries", str(canary_file), *cfg]),
               Stage("optimize", ["optimize", "--run", str(out), "--canaries", str(canary_file), *cfg]),
               Stage("report", ["report", "--run", str(out)])]
    return stages


def run_process(stage: Stage, log: Path) -> int:
    """Run one stage as ``python -m forgeai.cli <stage>``, echoing its output and appending it to the build log."""
    proc = subprocess.Popen([sys.executable, "-m", "forgeai.cli", *stage.argv], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    with log.open("a", encoding="utf-8") as handle:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            handle.write(line)
    return proc.wait()


def run_build(brief: Path, docs: Path, out: Path, config: Path, *, non_interactive: bool, resume: bool, canaries: Path | None = None, judge: str = "llama3.1:8b",
              run_stage: Callable[[Stage, Path], int] = run_process, echo: Callable[[str], None] = print) -> int:
    """Run (or resume) the whole pipeline. Returns 0 when every stage finished, else the exit code of the stage that failed."""
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / STATE
    state: dict[str, dict] = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    if state and not resume:
        echo(f"{out} already holds a build ({', '.join(state)}). Use --resume to continue it, or a new --out folder.")
        return 2
    stages = plan(brief, docs, out, config, canaries, non_interactive, judge)
    echo(f"forgeai build: {len(stages)} stages -> {out}; expected runtime {EXPECTED}. Close other heavy programs (IDE, browser) first.")
    log = out / "build.log"
    for stage in stages:
        if state.get(stage.name, {}).get("done"):
            echo(f"[skip] {stage.name}: already done")
            continue
        echo(f"[run] {stage.name}")
        started = time.time()
        code = run_stage(stage, log)
        ok = code in OK_EXIT.get(stage.name, {0})
        state[stage.name] = {"exit": code, "done": ok, "seconds": round(time.time() - started, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        if not ok:
            echo(f"[FAILED] {stage.name} exited {code}. Fix the cause, then run the same command with --resume. Log: {log}")
            return code or 1
        if code:
            echo(f"[warn] {stage.name} exited {code} (accepted: see the stage output); continuing")
    echo(f"forgeai build finished. Report: {out / '05_final' / 'report.md'}   Agent: {out / '05_final' / 'agent.yaml'}")
    return 0
