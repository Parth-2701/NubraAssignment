from __future__ import annotations

from app.pipeline.steps import deterministic_decompose, keyword_hits


def concerns_for(scenario: str) -> list[str]:
    return deterministic_decompose(scenario).concerns


def test_keyword_must_be_a_whole_word():
    assert not keyword_hits("retail clients want a trading api", ("ai",))
    assert keyword_hits("we use ai to pick stocks", ("ai",))
    assert not keyword_hits("extra capacity", ("ra",))
    assert keyword_hits("a registered ra firm", ("ra",))


def test_retail_does_not_trigger_ai_topic():
    concerns = concerns_for("A broker lets retail clients place orders through its trading platform.")
    assert "use of AI tools" not in concerns


def test_ai_word_triggers_ai_topic():
    assert "use of AI tools" in concerns_for("An analyst uses AI to screen stocks for subscribers.")


def test_multi_word_phrases_match_with_boundaries():
    assert "white box and black box algos" in concerns_for("We sell a black box strategy.")
    assert "white box and black box algos" not in concerns_for("We sell a blackboxer strategy.")


def test_actor_detection_uses_whole_words():
    actors = deterministic_decompose("The extra capacity was bought by an app vendor.").actors
    assert "research analyst" not in actors
    assert "algo provider / fintech" in actors
