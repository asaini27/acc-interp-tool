"""OpenAI-compatible backend (pip install openai): OpenAI itself, or any provider or server that speaks
the same chat-completions API (set api.base_url). The key comes from OPENAI_API_KEY, or the env var
named in api.key_env. temperature, max_tokens and seed are sent as configured; api.extra is added to
every request (e.g. {max_completion_tokens: 4096} for models that reject max_tokens).
"""
import os

from openai import OpenAI

from .llm import run_parallel


class OpenAICompatible:
    def __init__(self, c, stop):
        api = c["api"]
        key = os.environ.get(api["key_env"] or "OPENAI_API_KEY")
        self.client = OpenAI(api_key=key, base_url=api["base_url"], max_retries=8)
        self.workers = api["concurrency"]
        self.kw = dict(model=c["model"], temperature=c["temperature"], max_tokens=c["max_tokens"], seed=c["seed"])
        if stop:
            self.kw["stop"] = stop[:4]                           # the API takes at most 4
        self.kw.update(api["extra"])

    def one(self, messages):
        r = self.client.chat.completions.create(messages=messages, **self.kw)
        return r.choices[0].message.content or ""

    def generate(self, conversations):
        return run_parallel(self.one, conversations, self.workers)
