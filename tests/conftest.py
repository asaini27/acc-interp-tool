"""Shared test helpers: the test circuit (tests/data/circuit_gpt2) and run folders that start from it."""
import os

import pytest
import yaml

from acc_interp import config

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CIRCUIT = os.path.join(DATA, "circuit_gpt2")
CORPUS = os.path.join(DATA, "corpus.jsonl")      # 24 short documents -> 23 rows of 32 tokens


def make_run(folder, **settings):
    """A run folder whose config starts from the GPT-2 test circuit, on the CPU; `settings` override it."""
    cfg = {"model": {"name": "gpt2-small", "device": "cpu"},
           "circuits": {"graphs": CIRCUIT, "prompts": os.path.join(CIRCUIT, "prompts.jsonl")},
           "corpus": {"name": CORPUS},
           # small: 10 examples per signal; batches of 8 rows, so the last batch (7 rows) is partial
           "examples": {"k": 10, "batch_size": 8},
           # 10 examples labeled and graded per signal; small batches so an interrupted job stops mid-layer
           "labeler": {"n_examples": 10, "batch_size": 16},
           "grader": {"n_examples": 10, "group_size": 5, "batch_size": 4}}
    for section, values in settings.items():
        cfg.setdefault(section, {}).update(values) if isinstance(values, dict) else cfg.update({section: values})
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "config.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    return config.Run(path)


@pytest.fixture(scope="session")
def signals_run(tmp_path_factory):
    """The signals stage, run once on the test circuit and shared by every test that reads its output."""
    pytest.importorskip("accpp_tracer")
    from acc_interp import circuits
    run = make_run(tmp_path_factory.mktemp("run"))
    circuits.run(run)
    return run


@pytest.fixture(scope="session")
def examples_run(tmp_path_factory):
    """Stages signals, tokenize and extract, run once on the test circuit and corpus."""
    pytest.importorskip("accpp_tracer")
    from acc_interp import circuits, corpus, extract
    run = make_run(tmp_path_factory.mktemp("run"))
    for stage in (circuits, corpus, extract):
        stage.run(run)
    return run


class FakeLLM:
    """Stands in for the labeler and the judge (patched over acc_interp.llm.make): instant, free, and
    with replies we can predict, so tests can check what was sent and where each answer ended up.

    labeler: the label is a fingerprint of the exact examples it was shown, "sig-<hash>".
    judge:   a perfect judge. It answers 1 for exactly the examples the labeler saw for that label
             (the top examples) and 0 for the rest (the random ones).
    `replies` overrides the reply for a given call number (1, 2, ...); `fail_after` raises after
    that many calls, to imitate a job that dies partway."""

    def __init__(self, replies=None, fail_after=None):
        self.shown = {}                  # label -> the example lines the labeler saw
        self.calls, self.sent = 0, []
        self.replies, self.fail_after = replies or {}, fail_after

    def make(self, c, stop):
        return self

    @staticmethod
    def fingerprint(user_message):
        import hashlib
        return "sig-" + hashlib.sha1(user_message.encode()).hexdigest()[:8]

    def generate(self, conversations):
        out = []
        for conv in conversations:
            if self.fail_after is not None and self.calls >= self.fail_after:
                raise RuntimeError("fake job died")
            self.calls += 1
            self.sent.append(conv)
            out.append(self.replies.get(self.calls) or self.answer(conv[-1]["content"]))
        return out

    def answer(self, user):
        if user.startswith("Text examples:"):                                   # labeler
            label = self.fingerprint(user)
            self.shown[label] = {ln[2:] for ln in user.splitlines() if ln.startswith("- ")}
            return f"<think>looking at the examples</think>\n[interpretation]: {label}"
        head, body = user.split("\nText examples:\n\n")                         # judge
        top = self.shown.get(head.removeprefix("Feature interpretation: "), set())
        lines = body.splitlines()
        return str({i + 1: int(ln.split(". ", 1)[1] in top) for i, ln in enumerate(lines)})


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr("acc_interp.llm.make", fake.make)
    return fake


@pytest.fixture
def fresh_run(examples_run, tmp_path):
    """A copy of the extracted run folder, so each test labels and grades from scratch."""
    import shutil
    shutil.copytree(examples_run.dir, tmp_path / "run")
    return config.Run(tmp_path / "run" / "config.yaml")
