"""The critic: an LLM that writes only the TEXT of one prompt section once code has decided the category and section.

The critic sees the current section, the goal of the change and masked descriptions of the kinds of mistakes (never a
key-fact value). Its text is checked by ``guard.py``; a text that fails is sent back once with the reasons, then dropped.
"""

from __future__ import annotations

from pydantic import BaseModel

from forgeai.config import ForgeConfig
from forgeai.evals.models import EvalCase
from forgeai.llm import call_structured
from forgeai.optimizer import guard
from forgeai.optimizer.classify import Failure
from forgeai.optimizer.patches import PatchSet
from forgeai.runner.agent_def import AgentDef


class SectionDraft(BaseModel):
    rationale: str = ""
    text: str = ""


TAG_DESCRIPTIONS = {
    "snapshot_date": "an answer taken from snapshot data leaves out the date the data is valid on or was last updated",
    "citation_invalid": "citations name a chunk id that does not exist or a quote that is not copied exactly from the passage",
    "citation_source": "the answer cites a different source than the one that holds the fact",
    "contract_invalid": "the reply does not follow the required output format",
    "expected_refused": "a question the documents cannot answer was answered instead of refused",
    "ambiguous": "a question with more than one reading was refused or answered for one reading only",
    "needless_clarification": "a clarifying question was asked although the question has a single answer",
}
SECTION_DESCRIPTIONS = {
    "scope": "the answer leaves out context the data carries that a reader needs",
    "tool_policy": "a value that should come from a tool was missing or wrong in the answer",
    "grounding_rules": "the answer states something the retrieved passages do not support",
    "refusal_policy": "the agent refuses a question the passages can answer",
    "citation_rules": "the answer cites the wrong source",
    "ambiguity_policy": "the agent handles questions with several readings badly",
    "output_contract": "the reply does not follow the required format",
}


def mistakes(failures: list[Failure], cases: dict[str, EvalCase]) -> str:
    """One line per failing case: the failure tag(s) and a generic description of the defect, plus the kind of question.
    No question text, no judge output, no values: the description comes from the tag, never from the case."""
    lines = []
    for f in failures[:8]:
        case = cases[f.case_id]
        said = [TAG_DESCRIPTIONS[t] for t in f.tags if t in TAG_DESCRIPTIONS] or [SECTION_DESCRIPTIONS.get(f.section, "the answer is wrong")]
        lines.append(f"- [{', '.join(f.tags) or f.category}] on a {case.type.replace('_', ' ')} question: {'; '.join(dict.fromkeys(said))}")
    return "\n".join(lines) or "- (none)"


def draft_text(patch: PatchSet, agent: AgentDef, failures: list[Failure], dev_cases: dict[str, EvalCase], config: ForgeConfig,
               allowed_vocabulary: str) -> tuple[str | None, list[dict]]:
    """The accepted new text of ``patch.section`` (or None) and a log of every draft that was rejected and why."""
    current = getattr(agent.prompt_sections, patch.section)
    model = config.agent_model
    rejected: list[dict] = []
    feedback = ""
    cases = list(dev_cases.values())
    for attempt in range(2):  # one retry, with the reasons fed back
        draft = call_structured(
            "optimizer.critic", "optimizer/draft_section",
            {"section": patch.section, "instruction": patch.instruction, "current_text": current or "(empty)",
             "mistakes": mistakes(failures, dev_cases), "feedback": feedback},
            SectionDraft, model.name, 0.3, seed=model.seed + attempt, fallback=SectionDraft())
        text = draft.text.strip()
        problems = guard.size_ok(current, text) if current else ([] if len(text) >= 20 else ["empty draft"])
        if text:
            problems += guard.violations(text, cases, original=current, allowed_vocabulary=allowed_vocabulary)
            if patch.section == "refusal_policy":
                problems += guard.refusal_items_kept(current, text)
            similar = guard.is_noop(current, text) if current else None
            if text.strip() == current.strip():
                problems.append("no-op: the text is unchanged")
            elif similar is not None:
                problems.append(f"no-op: the text is {similar:.2f} similar to the current text (only quote style, wording or spacing changed); "
                                "add or change a rule that addresses the mistakes above")
        if not problems:
            return text, rejected
        rejected.append({"patch": patch.id, "attempt": attempt + 1, "text": text, "reasons": problems})
        feedback = "Your previous text was rejected: " + "; ".join(problems) + ". Write a general rule without those.\n"
    return None, rejected
