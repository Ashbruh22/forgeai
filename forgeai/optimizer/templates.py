"""Deterministic rule templates for prompt patches (P7.3).

A text patch is, wherever a template fits, a fixed generic rule from ``forgeai/prompts/patches/<name>.md`` filled ONLY
with terms taken from ``requirements.yaml`` (topic names, gap aspects and redirects, must-refuse items, scope lists, the
name of a snapshot field) and appended to the section it targets. Nothing of a dev case is read, so the anti-overfitting
guard has nothing to object to but a template that was filled badly. The critic (an LLM) is only the fallback for a
failure tag no template fits or whose variables the requirements cannot fill; ``loop.py`` logs which one wrote a patch.

The same ``PatchContext`` supplies the guard's allowlist: words that come from the requirements may appear in a rule.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from forgeai.intake.schema import Requirements
from forgeai.prompts import load_prompt

_FIELD = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_FIELD_HINT = ("snapshot", "as_of", "valid", "updated", "effective")
# patch id (after the category) -> template file
TEMPLATE_OF = {"gap_refusal": "gap_refusal", "snapshot_dates": "snapshot_dates", "ambiguity_policy": "ambiguity_policy",
               "citation_format": "citation_format", "scope": "scope"}


def _gap_name(gap) -> str:  # noqa: ANN001
    """The name of an unsupported aspect: its aspect, else the item the brief asked for (quoted in the description), else the description."""
    if gap.aspect:
        return gap.aspect
    quoted = re.search(r"'([^']{4,120})'", gap.description)
    return quoted.group(1) if quoted else gap.description


@dataclass
class PatchContext:
    topics: list[str] = field(default_factory=list)  # must-answer topics
    snapshot_topics: list[str] = field(default_factory=list)  # topics whose evidence carries a snapshot date
    snapshot_field: str = ""
    gaps: list[str] = field(default_factory=list)  # the unsupported aspects (live data, missing documents)
    redirects: list[str] = field(default_factory=list)
    refuse_topics: list[str] = field(default_factory=list)
    scope_in: list[str] = field(default_factory=list)
    scope_out: list[str] = field(default_factory=list)
    extra_terms: list[str] = field(default_factory=list)  # purpose, audience, reasons: allowed vocabulary only

    @classmethod
    def from_requirements(cls, req: Requirements) -> PatchContext:
        text = " ".join([*[g.description for g in req.gaps], *[g.detail for g in req.assumptions_rejected],
                         *[e for g in req.assumptions_rejected for e in g.evidence], *[e for g in req.gaps for e in g.evidence]])
        fields = [m for m in _FIELD.findall(text.lower()) if m != "snapshot_as_of" and any(h in m for h in _FIELD_HINT)]
        redirects = list(dict.fromkeys([g.redirect for g in req.gaps if g.redirect] + [r.redirect for r in req.must_refuse_topics if r.redirect]))
        return cls(
            topics=[t.topic for t in req.must_answer_topics],
            snapshot_topics=[t.topic for t in req.must_answer_topics if t.snapshot_as_of],
            snapshot_field=fields[0] if fields else "",
            gaps=[_gap_name(g) for g in req.gaps if g.recommended_action != "warn" and _gap_name(g)],
            redirects=redirects, refuse_topics=[r.topic for r in req.must_refuse_topics],
            scope_in=list(req.scope.in_), scope_out=list(req.scope.out),
            extra_terms=[req.purpose, req.audience, *[r.reason for r in req.must_refuse_topics], *[g.description for g in req.gaps]])

    def vocabulary(self) -> str:
        """Every term the requirements use: the guard lets a rule contain them (a gap name, a topic, a snapshot field)."""
        field_words = [self.snapshot_field.replace("_", " "), self.snapshot_field] if self.snapshot_field else []
        parts = [*self.topics, *self.gaps, *self.redirects, *self.refuse_topics, *self.scope_in, *self.scope_out, *field_words, *self.extra_terms]
        return " ".join(p for p in parts if p)


@dataclass(frozen=True)
class Rendered:
    template: str
    version: int
    rule: str  # the filled rule
    text: str  # the section text after appending it


@dataclass(frozen=True)
class Unfit:
    reason: str


def _join(items: list[str]) -> str:
    return "; ".join(dict.fromkeys(i.strip().rstrip(".") for i in items if i.strip()))


def render(patch_id: str, current: str, context: PatchContext | None) -> Rendered | Unfit:
    """The section text with the template's rule appended, or why no template can be used."""
    name = TEMPLATE_OF.get(patch_id.split("/", 1)[1])
    if name is None:
        return Unfit("no template for this patch")
    if context is None:
        return Unfit("no requirements context")
    values: dict[str, dict[str, str]] = {
        "gap_refusal": {"gaps": _join(context.gaps), "redirects": _join(context.redirects)},
        "snapshot_dates": {"field": context.snapshot_field or "a date field of the data", "topics": _join(context.snapshot_topics)},
        "ambiguity_policy": {"topics": _join(context.topics)},
        "citation_format": {},
        "scope": {"in_scope": _join(context.scope_in or context.topics), "out_scope": _join(context.scope_out + context.refuse_topics)},
    }
    given = values[name]
    empty = [k for k, v in given.items() if not v]
    if empty:
        return Unfit(f"the requirements have nothing for {', '.join(empty)}")
    prompt = load_prompt(f"patches/{name}")
    rule, _ = prompt.render(given)
    if rule in current:
        return Rendered(name, prompt.version, rule, current)  # already there: the loop skips it as a no-op
    return Rendered(name, prompt.version, rule, (current.rstrip() + "\n\n" + rule) if current.strip() else rule)
