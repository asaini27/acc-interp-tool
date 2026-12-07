"""
Stages `label` and `grade` with a stand-in LLM (conftest.FakeLLM): the right examples go out,
and every label and verdict comes back to the right signal and the right example.
Test config: 10 top examples labeled per signal; judged as 10 top + 10 random, in 2 prompts of 5 + 5.
"""
import os
import shutil

import h5py
import numpy as np
import pytest
from transformers import AutoTokenizer

from acc_interp import config, grade, label
from conftest import FakeLLM

N = 10


def labels(run):
    """examples.h5 after grading -> {(layer, signal): label}, plus the truth / judge arrays."""
    out = {}
    with h5py.File(run.examples, "r") as f:
        for name, g in f.items():
            L = int(name.split("_")[1])
            for i, lab in enumerate(g["topk_interpretations"][:]):
                out[(L, i)] = (lab.decode(), g["scoring_labels"][i], g["scoring_labels_pred"][i])
    return out


def overlaps(run):
    """{(layer, signal): how many of its random examples are also among its top examples}. Random
    examples are drawn uniformly from all pairs, as in the paper, so on a small corpus a few can be."""
    out = {}
    with h5py.File(run.examples, "r") as f:
        for name, g in f.items():
            for i, (top, rnd) in enumerate(zip(g["topk_indices"][:, :N], g["random_indices"][:, :N])):
                out[(int(name.split("_")[1]), i)] = sum(tuple(r) in {tuple(t) for t in top} for r in rnd)
    return out


def judged_right(run):
    """The perfect judge's answers equal the truth, except that a random example which is also a
    top example is (correctly) judged to fit."""
    over = overlaps(run)
    for k, (_, truth, pred) in labels(run).items():
        assert ((truth == pred) | ((truth == 0) & (pred == 1))).all(), k
        assert ((truth == 0) & (pred == 1)).sum() == over[k], k
    return sum(v > 0 for v in over.values())


def test_label_parsing():
    assert label.extract_label("<think>hmm</think>\n[interpretation]: names of people") == "names of people"
    assert label.extract_label("<think>hmm</think>\nSo: No valid interpretation found.") == "no valid interpretation found"
    assert label.extract_label("<think>ran out of tokens") is None
    assert label.extract_label("[interpretation]: commas", reasoning=False) == "commas"


def test_judge_reply_parsing():
    assert grade.parse("{1: 1, 2: 0, 3: 1}", 3).tolist() == [1, 0, 1]
    assert grade.parse("```python\n{1: 1, 2: 0}\n```", 2).tolist() == [1, 0]
    assert grade.parse("{1: 1, 2: 0}", 3).tolist() == [-1, -1, -1]                       # wrong count
    assert grade.parse("Sure! {1: 1, 2: 0}", 2).tolist() == [-1, -1]                      # strict (vllm)
    assert grade.parse("Sure! {1: 1, 2: 0}", 2, lenient=True).tolist() == [1, 0]          # API backends


def test_each_signal_is_labeled_from_its_own_top_examples(fresh_run, fake_llm):
    label.run(fresh_run)
    tokens = np.load(fresh_run.tokens)
    tok = AutoTokenizer.from_pretrained(fresh_run.tokenizer)
    system = open(label.PROMPT).read()
    n = 0
    with h5py.File(fresh_run.examples, "r") as f:
        for name, g in f.items():
            with h5py.File(os.path.join(fresh_run.labels_dir, f"{name}.h5"), "r") as lf:
                got = [x.decode() for x in lf["topk_interpretations"][:]]
            for i, idx in enumerate(g["topk_indices"][:, :N]):
                msg = label.build_messages(idx, tokens, tok, system)
                assert msg[0]["content"] == system
                assert got[i] == FakeLLM.fingerprint(msg[1]["content"]), (name, i)
                n += 1
    assert n == fake_llm.calls == 118


def test_a_perfect_judge_matches_the_truth(fresh_run, fake_llm):
    """Examples are shuffled before the judge sees them; its answers must still line up."""
    label.run(fresh_run)
    grade.run(fresh_run)
    for lab, truth, pred in labels(fresh_run).values():
        assert lab.startswith("sig-")
        assert sorted(truth.tolist()) == [0] * N + [1] * N
    assert judged_right(fresh_run) == 2              # on this corpus, 2 signals have such an overlap
    assert fake_llm.calls == 118 + 118 * 2


def test_unfinished_label_is_not_graded(fresh_run, fake_llm):
    fake_llm.replies = {1: "<think>still thinking when max_tokens ran out"}
    label.run(fresh_run)
    grade.run(fresh_run)
    first = min(labels(fresh_run))
    lab, truth, _ = labels(fresh_run)[first]
    assert lab == "" and (truth == -1).all()
    assert all((t != -1).all() for k, (_, t, _) in labels(fresh_run).items() if k != first)


def test_unreadable_judge_reply(fresh_run, fake_llm):
    label.run(fresh_run)
    fake_llm.replies = {118 + 1: "I think most of them fit."}       # the first judge prompt: 5 top + 5 random
    grade.run(fresh_run)
    _, truth, pred = labels(fresh_run)[min(labels(fresh_run))]
    assert (pred == -1).sum() == 10 and (pred[truth == -1] == -1).all()


def test_label_split_over_two_jobs_then_rerun(fresh_run, fake_llm):
    label.run(fresh_run, task=1, ntasks=2)
    first = fake_llm.calls
    label.run(fresh_run, task=2, ntasks=2)
    assert 0 < first < 118 and fake_llm.calls == 118
    label.run(fresh_run)                                           # everything done: nothing sent
    assert fake_llm.calls == 118


def test_grade_resumes_where_it_stopped(fresh_run, fake_llm, examples_run, tmp_path):
    label.run(fresh_run)
    fake_llm.fail_after = 118 + 50                                 # dies partway through grading
    with pytest.raises(RuntimeError):
        grade.run(fresh_run)
    with h5py.File(fresh_run.examples, "r") as f:                  # signals whose batch was saved before it died
        saved = sum(int((g["scoring_labels"][:] != 0).any(axis=1).sum()) for g in f.values() if "scoring_labels" in g)
    assert 0 < saved < 118
    sent_before = fake_llm.calls
    fake_llm.fail_after = None
    grade.run(fresh_run)
    assert fake_llm.calls - sent_before == (118 - saved) * 2       # only the rest is sent again
    judged_right(fresh_run)
