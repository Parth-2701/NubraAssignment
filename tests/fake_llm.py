from __future__ import annotations

import asyncio
import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

PASSAGE = re.compile(r"\[(\d\d-p\d+-c\d+)\] [^\n]*\n(.+?)(?=\n\n\[\d\d-p|\Z)", re.DOTALL)
FAKE_QUOTE = "the exchange shall permit unregistered entities to share one api key among all users"


@dataclass
class FakeLLM:
    latency_s: float = 0.0
    fail_rate: float = 0.0
    fail_status: int = 500
    fail_models: set[str] = field(default_factory=set)
    hang_models: set[str] = field(default_factory=set)
    model_faults: dict[str, list[int | Exception | str]] = field(default_factory=dict)
    omit_usage_models: set[str] = field(default_factory=set)
    custom_handler: Callable[[httpx.Request, dict], httpx.Response | None] | None = None
    seed: int = 7
    calls: int = 0
    in_flight: int = 0
    max_in_flight: int = 0
    by_model: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.random = random.Random(self.seed)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = body["model"]
        self.calls += 1
        self.by_model[model] = self.by_model.get(model, 0) + 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if model in self.hang_models:
                await asyncio.Event().wait()
            if self.latency_s:
                await asyncio.sleep(self.latency_s)
            if self.custom_handler is not None:
                custom = self.custom_handler(request, body)
                if custom is not None:
                    return custom
            if model in self.model_faults and self.model_faults[model]:
                fault = self.model_faults[model].pop(0)
                if isinstance(fault, Exception):
                    raise fault
                if fault == "malformed_json":
                    return httpx.Response(200, text="not-valid-json")
                if fault == "empty":
                    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": ""}}]})
                if isinstance(fault, int):
                    headers = {"Retry-After": "0.05"} if fault in (429, 503) else {}
                    return httpx.Response(fault, json={"error": {"message": f"injected {fault}"}}, headers=headers)
            if model in self.fail_models or (self.fail_rate and self.random.random() < self.fail_rate):
                return httpx.Response(self.fail_status, json={"error": {"message": "injected failure"}})
            anthropic = request.url.path.endswith("/messages")
            if anthropic:
                system = body.get("system", "")
                user = body["messages"][-1]["content"]
            else:
                system = next((m["content"] for m in body["messages"] if m["role"] == "system"), "")
                user = body["messages"][-1]["content"]
            text = respond(system, user, bad="bad" in model)
            tokens_in = (len(system) + len(user)) // 4
            tokens_out = len(text) // 4
            if anthropic:
                payload = {
                    "id": f"msg_fake_{self.calls}",
                    "model": model,
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": text}],
                }
                if model not in self.omit_usage_models:
                    payload["usage"] = {"input_tokens": tokens_in, "output_tokens": tokens_out}
                return httpx.Response(200, json=payload)
            payload = {
                "id": f"chatcmpl_fake_{self.calls}",
                "model": model,
                "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            }
            if model not in self.omit_usage_models:
                payload["usage"] = {"prompt_tokens": tokens_in, "completion_tokens": tokens_out}
            return httpx.Response(200, json=payload)
        finally:
            self.in_flight -= 1


def respond(system: str, user: str, bad: bool) -> str:
    if system.startswith("You analyse business scenarios"):
        words = re.findall(r"[a-zA-Z]{4,}", user)
        return json.dumps({
            "actors": ["stock broker"], "activities": ["offer API trading"], "concerns": ["registration"],
            "queries": [" ".join(words[i : i + 4]) for i in range(0, min(len(words), 24), 4)] or ["algo trading"],
        })
    if system.startswith("You are a senior compliance analyst"):
        passages = PASSAGE.findall(user)[:3]
        steps = []
        for pid, text in passages:
            quote = FAKE_QUOTE if bad else " ".join(text.split()[:14])
            steps.append({"step": f"Comply with the rule in {pid}", "why": "Required by the cited passage.",
                          "citations": [{"passage_id": pid, "quote": quote}]})
        not_allowed = []
        if passages and "shared" in user.lower():
            pid, text = passages[0]
            quote = FAKE_QUOTE if bad else " ".join(text.split()[:14])
            not_allowed.append({"what": "Sharing one API key across users", "alternative": "Per-client keys via a registered broker",
                                "citations": [{"passage_id": pid, "quote": quote}]})
        return json.dumps({
            "plan": steps, "not_allowed": not_allowed,
            "open_questions": [{"question": "Is the fee model regulated?", "why_unclear": "Not addressed."}],
            "documents_relied_on": [],
        })
    if system.startswith("You check whether quoted evidence"):
        ids = re.findall(r'"id": "([pn]\d+)"', user)
        return json.dumps({"verdicts": [{"id": i, "supported": True, "reason": "ok"} for i in ids]})
    if system.startswith("You grade an answer"):
        reference = json.loads(user.split("Reference:\n", 1)[1].split("\n\nAnswer:\n", 1)[0])
        answer = json.loads(user.split("\n\nAnswer:\n", 1)[1].split("\n\nClaims with evidence:\n", 1)[0])
        has_plan = bool(answer["plan"])
        ids = re.findall(r'"id": "([pn]\d+)"', user.split("Claims with evidence:", 1)[1])
        return json.dumps({
            "key_points": [has_plan] * len(reference["key_points"]),
            "not_allowed": [bool(answer["not_allowed"])] * len(reference["not_allowed"]),
            "open_questions": [True] * len(reference["open_questions"]),
            "claims": [{"id": i, "supported": True} for i in ids],
        })
    return "{}"