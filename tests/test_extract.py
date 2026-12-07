"""
Stages `tokenize` and `extract` on the test corpus (tests/data/corpus.jsonl, 24 documents -> 23 rows
of 32 tokens) and the GPT-2 test circuit's 118 signals, 10 examples each.
"""
import json

import h5py
import numpy as np
import pytest
import torch

from acc_interp import corpus, extract
from conftest import CORPUS, make_run

ROWS, WINDOW, K = 23, 32, 10


def layers(run):
    with h5py.File(run.examples, "r") as f, h5py.File(run.cfg["signals"], "r") as s:
        for name in f:
            yield int(name.split("_")[1]), {k: v[:] for k, v in f[name].items()}, {k: v[:] for k, v in s[name].items()}


@pytest.fixture(scope="module")
def scores(examples_run):
    """Brute force, independent of extract.py: the score of every (row, dest, src) pair for every
    signal, with pairs the ranking skips (src after dest, or attention below uniform) set to -inf.
    score = (x_d . S_U + b_u) * (x_s . S_V + b_v), x = the residual entering the head (ln1 output);
    b_u, b_v: the head's query/key biases mapped back to the residual and dotted with the signal."""
    from transformer_lens import HookedTransformer
    torch.set_grad_enabled(False)
    model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
    tokens = torch.from_numpy(np.load(examples_run.tokens).astype(np.int64))
    _, cache = model.run_with_cache(tokens)
    allowed = torch.tril(torch.ones(WINDOW, WINDOW, dtype=torch.bool))
    out = {}
    for L, _, sig in layers(examples_run):
        x, pattern = cache[f"blocks.{L}.ln1.hook_normalized"], cache[f"blocks.{L}.attn.hook_pattern"]
        for i, (su, sv, meta) in enumerate(zip(sig["S_U"], sig["S_V"], sig["metadata"])):
            h = int(meta[1])
            b_u = model.b_Q[L, h] @ torch.linalg.pinv(model.W_Q[L, h]) @ torch.tensor(su)
            b_v = model.b_K[L, h] @ torch.linalg.pinv(model.W_K[L, h]) @ torch.tensor(sv)
            u, v = x @ torch.tensor(su) + b_u, x @ torch.tensor(sv) + b_v          # (rows, positions)
            s = u[:, :, None] * v[:, None, :]                                      # (rows, dest, src)
            uniform = 1.0 / torch.arange(1, WINDOW + 1).view(1, WINDOW, 1)
            s[~allowed.expand_as(s) | (pattern[:, h] < uniform)] = -float("inf")
            out[(L, i)] = s
    return out


def test_tokenize_makes_rows_and_saves_its_tokenizer(examples_run):
    from transformers import AutoTokenizer
    toks = np.load(examples_run.tokens)
    assert toks.shape == (ROWS, WINDOW) and toks.dtype == np.int32
    tok = AutoTokenizer.from_pretrained(examples_run.tokenizer)
    first = json.loads(open(CORPUS).readline())["text"]
    assert tok.decode(toks[0]).startswith(first[:40])


def test_per_doc_tokenization(tmp_path):
    """per_doc: each document's tokens, then <eos>, all joined and cut into rows; the rest dropped."""
    from transformers import AutoTokenizer
    run = make_run(tmp_path, corpus={"tokenization": "per_doc"})
    corpus.run(run)
    tok = AutoTokenizer.from_pretrained("gpt2")
    flat = [t for line in open(CORPUS) for t in tok(json.loads(line)["text"])["input_ids"] + [tok.eos_token_id]]
    n = len(flat) // WINDOW
    assert np.array_equal(np.load(run.tokens), np.array(flat[:n * WINDOW]).reshape(n, WINDOW))


def test_examples_have_the_right_shape(examples_run):
    n = 0
    for L, ex, sig in layers(examples_run):
        ns = len(sig["S_U"])
        n += ns
        for kind in ("topk", "random"):
            assert ex[f"{kind}_indices"].shape == (ns, K, 3) and ex[f"{kind}_values"].shape == (ns, K)
            row, dest, src = np.moveaxis(ex[f"{kind}_indices"], -1, 0)
            assert (row < ROWS).all() and (src <= dest).all() and (dest < WINDOW).all()
    assert n == 118


def test_every_row_is_used(examples_run):
    """All 23 rows are scored, including the last partial batch (7 rows), which used to be dropped."""
    state = json.load(open(examples_run._state("extract")))
    assert state["rows"] == ROWS
    rows = np.concatenate([ex["topk_indices"][..., 0].ravel() for _, ex, _ in layers(examples_run)])
    assert rows.max() >= 16                  # some top examples come from the last batch


def test_top_examples_are_the_highest_scoring_pairs(examples_run, scores):
    for L, ex, _ in layers(examples_run):
        for i in range(len(ex["topk_values"])):
            s = scores[(L, i)]
            best = s.flatten().topk(K).values.numpy()
            assert np.allclose(ex["topk_values"][i], best, rtol=1e-4, atol=1e-4), (L, i)
            r, d, src = ex["topk_indices"][i].T                      # each stored pair has its stored score
            assert np.allclose(s[r, d, src].numpy(), ex["topk_values"][i], rtol=1e-4, atol=1e-4), (L, i)


def test_random_examples_are_distinct_and_score_lower(examples_run, scores):
    top, rnd = [], []
    for L, ex, _ in layers(examples_run):
        for i in range(len(ex["random_indices"])):
            idx = [tuple(p) for p in ex["random_indices"][i]]
            assert len(set(idx)) == K                                 # no pair drawn twice
            r, d, src = ex["random_indices"][i].T
            s = scores[(L, i)][r, d, src]
            rnd.append(s[torch.isfinite(s)].mean().item() if torch.isfinite(s).any() else -np.inf)
            top.append(ex["topk_values"][i].mean())
    assert np.mean(np.array(top) > np.array(rnd)) > 0.95


def test_extract_needs_tokenize_first(tmp_path):
    run = make_run(tmp_path)
    run.begin("signals", "signals")
    run.done("signals")
    with pytest.raises(SystemExit, match="needs 'tokenize'"):
        extract.run(run)
