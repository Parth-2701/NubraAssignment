from __future__ import annotations

from app.evaluation.caching import CachingGateway
from app.llm.types import LLMResult, Message


class StubGateway:
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    async def complete(self, **kwargs):
        self.calls += 1
        return LLMResult(text=self.texts.pop(0), model_id="m", input_tokens=1, output_tokens=1, cost_usd=0.0, latency_ms=1)


async def test_unparseable_output_is_not_cached():
    stub = StubGateway(["not json", '{"ok": true}', "unused"])
    gateway = CachingGateway(stub)
    args = dict(step="judge", chain=["m"], messages=[Message("user", "hi")], budget=None, max_output_tokens=10)
    assert (await gateway.complete(**args)).text == "not json"
    assert (await gateway.complete(**args)).text == '{"ok": true}'
    assert (await gateway.complete(**args)).text == '{"ok": true}'
    assert stub.calls == 2 and gateway.hits == 1
