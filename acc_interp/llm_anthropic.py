"""Claude API backend (pip install anthropic). Credentials come from ANTHROPIC_API_KEY (or the env var
named in api.key_env), or an `ant auth login` profile.

Current Claude models take no sampling settings, so labeler/grader temperature and seed are not
sent; how hard the model thinks is set with api.effort. The model's thinking comes back separately
from its answer, so only the answer text is returned. A request the model declines returns "",
which the pipeline treats like a missing label or an unparseable grade.
"""
import os

import anthropic

from .llm import run_parallel

# models that can hand a declined request to another model in the same call (server-side fallback)
FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")


class Claude:
    def __init__(self, c, stop):
        api = c["api"]
        key = os.environ.get(api["key_env"]) if api["key_env"] else None
        self.client = anthropic.Anthropic(api_key=key, max_retries=8) if key else anthropic.Anthropic(max_retries=8)
        self.workers = api["concurrency"]
        self.fallback = api["refusal_fallback"] and c["model"] in FALLBACK_MODELS
        self.kw = dict(model=c["model"],
                       max_tokens=max(c["max_tokens"], 16000),   # thinking counts toward max_tokens
                       **api["extra"])
        stop = [s for s in stop if s.strip()]                   # the API rejects whitespace-only stops
        if stop:
            self.kw["stop_sequences"] = stop
        if api["effort"]:
            self.kw["output_config"] = {"effort": api["effort"]}

    def one(self, messages):
        system, rest = messages[0]["content"], messages[1:]
        if self.fallback:
            r = self.client.beta.messages.create(system=system, messages=rest, betas=["server-side-fallback-2026-07-01"],
                                                 fallbacks="default", **self.kw)
        else:
            r = self.client.messages.create(system=system, messages=rest, **self.kw)
        if r.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in r.content if b.type == "text")

    def generate(self, conversations):
        return run_parallel(self.one, conversations, self.workers)
