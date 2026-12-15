from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ExpectedCitation(BaseModel):
    document: str
    page: int
    quote: str = ""


class Scenario(BaseModel):
    id: str
    scenario: str
    category: Literal["plan", "not_allowed", "unsettled", "amended"]
    key_points: list[str]
    expected_not_allowed: list[str] = Field(default_factory=list)
    expected_open_questions: list[str] = Field(default_factory=list)
    expected_citations: list[ExpectedCitation] = Field(default_factory=list)
    must_not_cite_as_current: list[str] = Field(default_factory=list)


def load_scenarios(path: Path) -> list[Scenario]:
    scenarios = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                scenarios.append(Scenario.model_validate(json.loads(line)))
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    return scenarios


def screening_subset(scenarios: list[Scenario], size: int) -> list[Scenario]:
    by_category: dict[str, list[Scenario]] = {}
    for s in scenarios:
        by_category.setdefault(s.category, []).append(s)
    picked: list[Scenario] = []
    while len(picked) < min(size, len(scenarios)):
        for group in by_category.values():
            remaining = [s for s in group if s not in picked]
            if remaining and len(picked) < size:
                picked.append(remaining[0])
    return picked
