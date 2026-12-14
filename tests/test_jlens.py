"""
Stage `jlens`: fitting J, the head output it reads, and the stage on the GPT-2 test circuit.
J is checked against gradients taken one output number at a time; the head output against the
attention layer's own per-head result.
"""
import csv
import json
import re

import pytest
import torch

from acc_interp import circuits, corpus, extract, grade, jlens, label, report, score
from conftest import make_run

pytest.importorskip("accpp_tracer")
WORDS = [" Mary", " John"]
SMALL = {"enabled": True, "words": WORDS, "dict_size": 200, "n_docs": 2, "seq_len": 16, "batch": 256}


@pytest.fixture(scope="module")
def gpt2():
    from transformer_lens import HookedTransformer
    model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def test_fit_matches_gradients(gpt2):
    """Each J_L row is the average over pairs t <= t' (t >= skip) of d h_target[t'] / d h_L[t]."""
    toks = gpt2.to_tokens("When Mary and John went to the store, John gave")[0]
    T, target, skip = len(toks), gpt2.cfg.n_layers - 2, 2
    J = jlens.fit(gpt2, [toks], target, skip, batch=256)
    n_pairs = sum(T - t for t in range(skip, T))
    for L in (0, 5, target - 1):
        held = {}

        def hold(x, hook):
            held["x"] = x.detach().requires_grad_(True)
            return held["x"]
        with torch.enable_grad():
            out = gpt2.run_with_hooks(toks[None], fwd_hooks=[(f"blocks.{L}.hook_resid_pre", hold)], stop_at_layer=target)
            for i in (0, 300, 767):
                row = torch.zeros(gpt2.cfg.d_model)
                for tp in range(T):
                    g = torch.autograd.grad(out[0, tp, i], held["x"], retain_graph=True)[0][0]
                    row += g[skip:tp + 1].sum(0)
                assert torch.allclose(J[L, i], row / n_pairs, rtol=1e-4, atol=1e-6), (L, i)


def test_head_output_is_what_the_head_adds(gpt2):
    """Summed over sources with the head's attention, OV . x_S is the head's own result."""
    toks = gpt2.to_tokens("When Mary and John went to the store, John gave a drink to")[0]
    gpt2.set_use_attn_result(True)
    try:
        _, cache = gpt2.run_with_cache(toks[None])
    finally:
        gpt2.set_use_attn_result(False)
    vs = [cache[f"blocks.{L}.attn.hook_v"][0] for L in range(gpt2.cfg.n_layers)]
    for L, h in ((0, 1), (9, 6), (10, 7)):
        pat = cache[f"blocks.{L}.attn.hook_pattern"][0, h]                  # dest x src
        outs = torch.stack([jlens.head_out(gpt2, vs, L, h, s) for s in range(len(toks))])
        assert torch.allclose(pat @ outs, cache[f"blocks.{L}.attn.hook_result"][0, :, h], atol=1e-4)


@pytest.fixture(scope="module")
def jlens_run(tmp_path_factory):
    """signals, tokenize and jlens on the test circuit, with a small J (2 documents of 16 tokens)."""
    run = make_run(tmp_path_factory.mktemp("run"), jlens=SMALL)
    for stage in (circuits, corpus, jlens):
        stage.run(run)
    return run


@pytest.fixture(scope="module")
def data(jlens_run):
    return json.load(open(jlens_run.path("jlens.json")))


def test_every_signal_read(data, jlens_run):
    import h5py
    with h5py.File(jlens_run.cfg["signals"], "r") as f:
        want = {(int(k.split("_")[1]), i) for k in f for i in range(len(f[k]["S_U"]))}
    assert {(s["layer"], s["index"]) for s in data["signals"]} == want and len(want) == 118
    assert data["target_layer"] == 10 and data["words"] == WORDS
    for s in data["signals"]:
        assert s["views"]["down"]["layer"] == s["layer"] >= s["views"]["up"]["layer"] >= 0
        for v in ("up", "down"):
            assert s["views"][v]["lens"] == ("J-lens" if s["views"][v]["layer"] < 10 else "logit lens")
            assert set(s["read"][v]) == {"S_U", "S_V"}


def test_ranks(data):
    """Ranks run 1..N over the dictionary; a word's rank read with - is its rank with + from the bottom."""
    N = data["dict_size"]
    assert 200 <= N <= 202                         # the 200 most frequent tokens, plus the words if not among them
    readings = []
    for s in data["signals"]:
        for v in s["read"].values():
            readings += [(r["pos"], r["neg"]) for r in v.values()]
        if "out" in s:
            readings.append((s["out"]["pos"], s["out"]["neg"]))
    for pos, neg in readings:
        assert len(pos["top"]) == len(neg["top"]) == 5 and set(pos["top"]).isdisjoint(neg["top"])
        for w in WORDS:
            assert 1 <= pos["ranks"][w] <= N and pos["ranks"][w] + neg["ranks"][w] == N + 1
            if pos["top"][0] == w:
                assert pos["ranks"][w] == 1


def test_prompt_readings(data):
    """Residual and head output on the traced prompt, at the tokens the downstream node names."""
    for s in data["signals"]:
        down = circuits.node(s["destination"])
        for v in ("up", "down"):
            r = s["resid"][v]
            assert (r["dest"]["token"], r["src"]["token"]) == tuple(x.split(" (")[0] for x in down[2:4])
            assert len(r["dest"]["top"]) == 5
        assert s["out"]["layer"] == s["layer"] + 1        # read where the head's output lands


def test_csv(jlens_run):
    rows = list(csv.DictReader(open(jlens_run.path("jlens.csv"))))
    assert len(rows) == 118
    assert {"signal_top", "signal_rank_Mary", "signal_rank_John", "head_output_top", "head_output_rank_Mary"} <= set(rows[0])
    assert all(len(r["signal_top"].split(" | ")) == 5 for r in rows)


def test_lens_reused(jlens_run, tmp_path, capsys):
    """Changing only the words redoes the readings but not J; changing the fit settings refits."""
    import shutil
    shutil.copytree(jlens_run.dir, tmp_path / "run")
    run = make_run(tmp_path / "run", jlens={**SMALL, "words": [" Mary"]})
    jlens.run(run, force=True)
    assert "reusing" in capsys.readouterr().out
    assert json.load(open(run.path("jlens.json")))["words"] == [" Mary"]
    run = make_run(tmp_path / "run", jlens={**SMALL, "n_docs": 1})
    jlens.run(run, force=True)
    assert "fitted J on 1 documents" in capsys.readouterr().out


def test_off_by_default(signals_run, capsys):
    jlens.run(signals_run)
    assert "jlens: off" in capsys.readouterr().out and signals_run.status("jlens") is None


def test_word_must_be_one_token(jlens_run, tmp_path):
    import shutil
    shutil.copytree(jlens_run.dir, tmp_path / "run")
    run = make_run(tmp_path / "run", jlens={**SMALL, "words": [" Washington state"]})
    with pytest.raises(SystemExit, match="single tokens"):
        jlens.run(run, force=True)


def test_report_shows_jlens(tmp_path, fake_llm):
    """The whole pipeline with the J-lens on: every signal in the report carries its readings."""
    run = make_run(tmp_path / "run", jlens=SMALL)
    for stage in (circuits, corpus, extract, jlens, label, grade, score, report):
        stage.run(run)
    html = open(run.path("report.html"), encoding="utf-8").read()
    page = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1))
    assert page["jlens"]["dict_size"] >= 200 and page["jlens"]["target"] == 10
    assert all(s["jlens"] and s["jlens"]["layer"] == s["layer"] for s in page["signals"])
