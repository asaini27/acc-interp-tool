"""
Stages `score` and `report`, and the whole pipeline end to end: ACC++ circuit -> report.html.
The statistics are checked against p-values worked out here by counting, without scipy.
"""
import csv
import json
import re
from math import comb

import h5py
import numpy as np
import pytest

from acc_interp import circuits, corpus, extract, grade, label, report, score

T, R = [1] * 10, [0] * 10                  # truth: 10 top examples, then 10 random ones


def fisher_greater(a, b, c, d):
    """One-sided Fisher exact p for [[top yes, top no], [random yes, random no]]: the chance of
    a or more yeses among the top examples if yeses were dealt out at random."""
    top, yes, n = a + b, a + c, a + b + c + d
    return sum(comb(yes, x) * comb(n - yes, top - x) for x in range(a, min(top, yes) + 1)) / comb(n, top)


def graded_file(path, rows):
    """A graded examples file with one layer: rows of (truth, judge answers)."""
    with h5py.File(path, "w") as f:
        g = f.create_group("layer_0")
        g["scoring_labels"] = np.array([t for t, _ in rows], dtype=np.float32)
        g["scoring_labels_pred"] = np.array([p for _, p in rows], dtype=np.float32)
    return path


CASES = {   # name: (truth, judge answers)
    "perfect":           (T + R, T + R),
    "no difference":     (T + R, [1] * 5 + [0] * 5 + [1] * 5 + [0] * 5),
    "no label":          ([-1] * 20, [-1] * 20),
    "half unreadable":   (T + R, [-1] * 5 + [1] * 5 + R),
    "judge unreadable":  (T + R, [-1] * 20),
    "only random read":  (T + R, [-1] * 10 + R),
    "yes to everything": (T + R, [1] * 20),
}


@pytest.fixture
def stats(tmp_path):
    out = score.judge_stats(graded_file(tmp_path / "g.h5", list(CASES.values())), alpha=0.05)
    return {name: out[(0, i)] for i, name in enumerate(CASES)}


def test_testable_signals(stats):
    assert {k for k, v in stats.items() if v is None} == {"no label", "judge unreadable", "only random read"}


def test_p_values_and_yes_rates(stats):
    expect = {"perfect": (10, 0, 0, 10), "no difference": (5, 5, 5, 5),
              "half unreadable": (5, 0, 0, 10), "yes to everything": (10, 0, 10, 0)}
    for name, (a, b, c, d) in expect.items():
        s = stats[name]
        assert s["p"] == pytest.approx(fisher_greater(a, b, c, d), rel=1e-9), name
        assert (s["yes_top"], s["yes_rand"]) == (a / (a + b), c / (c + d)), name
    assert stats["perfect"]["p"] == pytest.approx(1 / 184756)          # 1 / (20 choose 10)


def test_interpretable_after_fdr(stats):
    assert {k for k, v in stats.items() if v and v["pass"]} == {"perfect", "half unreadable"}


def test_benjamini_hochberg():
    assert score.bh_fdr([0.01, 0.02, 0.2, 0.9], 0.05).tolist() == [True, True, False, False]
    # step-up: 0.02 misses its own cutoff (0.05 * 1/4) but passes because a larger p-value (0.024) does
    assert score.bh_fdr([0.02, 0.024, 0.9, 0.9], 0.05).tolist() == [True, True, False, False]
    assert score.bh_fdr([0.04, 0.03, 0.045, 0.2], 0.05).tolist() == [False] * 4
    assert score.bh_fdr([], 0.05).tolist() == []


@pytest.fixture
def finished_run(fresh_run, fake_llm):
    """The rest of the pipeline on the extracted test run: label, grade, score, report."""
    label.run(fresh_run)
    grade.run(fresh_run)
    score.run(fresh_run)
    report.run(fresh_run)
    return fresh_run


def test_signals_csv_and_summary(finished_run):
    rows = list(csv.DictReader(open(finished_run.path("signals.csv"))))
    assert len(rows) == 118
    with h5py.File(finished_run.cfg["signals"], "r") as f:
        edges = {(str(L), str(i)): (u.decode(), v.decode())
                 for L in (k.split("_")[1] for k in f) for i, (u, v, _) in enumerate(f[f"layer_{L}"]["edges"][:])}
    for r in rows:
        assert (r["source"], r["destination"]) == edges[(r["layer"], r["index"])]
        assert r["label"].startswith("sig-") and r["testable"] == "True" and r["interpretable"] == "True"
        comp = circuits.node(r["source"])[1]                 # a head number, or 'MLP', 'AH bias', ...
        assert r["source_kind"] == ("AH" if isinstance(comp, int) else comp)
    # the perfect judge passes every signal; yes on random only where a random example is also a top one
    assert sum(float(r["yes_random"]) > 0 for r in rows) == 2
    s = json.load(open(finished_run.path("summary.json")))
    assert (s["signals"], s["testable"], s["interpretable"], s["fraction"]) == (118, 118, 118, 1.0)
    assert sum(d["signals"] for d in s["per_layer"].values()) == 118


def test_report_page(finished_run):
    html = open(finished_run.path("report.html"), encoding="utf-8").read()
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1))
    assert "__DATA__" not in html and data["title"].startswith("gpt2-small")
    assert (data["testable"], data["n_pass"]) == (118, 118)
    assert len(data["signals"]) == 25                         # report.per_group interpretable (none fail here)
    labels = {(int(r["layer"]), int(r["index"])): r["label"] for r in csv.DictReader(open(finished_run.path("signals.csv")))}
    for s in data["signals"]:
        assert s["label"] == labels[(s["layer"], s["index"])]
        assert len(s["top"]) == len(s["random"]) == 10
        for ex in s["top"] + s["random"]:
            assert len(ex["tokens"]) == 32 and 0 <= ex["src"] <= ex["dest"] < 32
        assert [ex["score"] for ex in s["top"]] == sorted((ex["score"] for ex in s["top"]), reverse=True)


def test_whole_pipeline_from_the_circuit(tmp_path, fake_llm):
    """Every stage in order on a new run folder, from the ACC++ graph to report.html."""
    from conftest import make_run
    run = make_run(tmp_path / "run")
    for stage in (circuits, corpus, extract, label, grade, score, report):
        stage.run(run)
    for name in ("signals", "tokenize", "extract", "grade"):
        assert run.status(name) == "done"
    assert json.load(open(run.path("summary.json")))["fraction"] == 1.0
    assert (tmp_path / "run" / "report.html").exists()
