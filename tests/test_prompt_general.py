from __future__ import annotations

import re

from app.pipeline import steps

SCENARIO_FACTS = (
    "99999",
    "5,000",
    "NASDAQ",
    "PaRRVA",
    "53939",
    "INSP",
    "finfluencer",
    "YouTube",
    "crypto",
    "offshore",
    "LLM",
    "CeFCoM",
    "1,51,000",
    "10 OPS",
    "Rs ",
    "3 months",
    "2 years",
    "NNF digit",
)


def all_prompt_text() -> str:
    return "\n".join(
        (steps.DECOMPOSE_SYSTEM, steps.DRAFT_SYSTEM, steps.VERIFY_SYSTEM, steps.QUESTION_CHECK_SYSTEM)
    )


def test_prompts_contain_no_scenario_specific_facts():
    text = all_prompt_text()
    for fact in SCENARIO_FACTS:
        assert fact not in text


def test_prompts_contain_no_circular_numbers_or_amounts():
    text = all_prompt_text()
    assert not re.search(r"\d{4,}", text)
    assert not re.search(r"\bRs\.?\s*\d", text)
    assert not re.search(r"\b(?:NSE|SEBI)/[A-Z]+/\d", text)


def test_concept_hints_contain_no_numbers():
    for keywords, concern, hint in steps.CONCEPT_TRIGGERS:
        assert not re.search(r"\d", concern + hint)
        assert all(not re.search(r"\d", keyword) for keyword in keywords)


def test_prompt_roles_stay_stable_for_routing():
    assert steps.DECOMPOSE_SYSTEM.startswith("You analyse business scenarios")
    assert steps.DRAFT_SYSTEM.startswith("You are a senior compliance analyst")
    assert steps.VERIFY_SYSTEM.startswith("You check whether quoted evidence")
