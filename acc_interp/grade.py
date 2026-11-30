"""Stage 4, grade: a judge LLM checks each label against a shuffled mix of top and random examples.

For each signal, n_examples top and n_examples random examples are split into prompts of
group_size of each; the judge marks every example 1 (fits the label) or 0. Written into
examples.h5 per layer: scoring_labels (1 = top, 0 = random, -1 = no label) and
scoring_labels_pred (the judge's answer, -1 = unparseable). All layers run in one process,
in order, so the shuffles are reproducible; a rerun resumes at the first ungraded signal.
"""
import ast
import os
import random
import re

import h5py
import numpy as np

from . import llm
from .config import layers_in
from .label import mark, merge

PROMPT = os.path.join(os.path.dirname(__file__), "prompts", "grade.txt")


def build_messages(top, rand, label, tokens, subject_tok, system, paper_truncation=False):
    lines = [f"- {mark(subject_tok, tokens[s], d, v)!r}" for s, d, v in list(top) + list(rand)]
    truth = np.array([1] * len(top) + [0] * len(rand))
    order = list(range(len(lines)))
    random.shuffle(order)
    width = max(map(len, lines))
    lines = [f"{i + 1}.{lines[j][1:]}" for i, j in enumerate(order)]   # "- 'text'" -> "3. 'text'"
    if paper_truncation:   # the paper's code kept these in a fixed-width numpy array, cutting the longest
        lines = [ln[:width] for ln in lines]
    user = f"Feature interpretation: {label}\nText examples:\n\n" + "\n".join(lines)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], truth[order]


def parse(text, n, lenient=False):
    text = text.replace("```python\n", "").replace("\n```", "")
    if lenient:   # API models may add a sentence around the dict; local runs stay exactly as before
        m = re.search(r"\{[^{}]*\}", text)
        text = m.group(0) if m else text
    try:
        d = ast.literal_eval(text.strip())
        if len(d) != n:
            return np.full(n, -1)
        return np.array([d[i] for i in range(1, n + 1)])
    except Exception:
        return np.full(n, -1)


def run(run, force=False):
    run.require("extract", "grade")
    if not run.begin("grade", "grade", force):
        return
    c = run.cfg["grader"]
    N, G = c["n_examples"], c["group_size"]
    merge(run)
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    import torch
    torch.manual_seed(c["seed"])
    from transformers import AutoTokenizer

    system = open(c["prompt"] or PROMPT).read().replace("{n}", str(2 * G))
    tokens = np.load(run.tokens, mmap_mode="r")
    subject_tok = AutoTokenizer.from_pretrained(run.tokenizer)
    model = llm.make(c, stop=["\n\n\n"])
    lenient = c["backend"] != "vllm"

    for L in layers_in(run.examples):
        with h5py.File(run.examples, "r+") as f:
            g = f[f"layer_{L}"]
            n_sig = g["topk_indices"].shape[0]
            for name in ("scoring_labels", "scoring_labels_pred"):
                if name in g and (force or g[name].shape[1] != 2 * N):
                    del g[name]
                if name not in g:
                    g.create_dataset(name, (n_sig, 2 * N), dtype=np.float32)
            graded = g["scoring_labels"][:]
        start = 0                                   # first signal not graded yet (rows start all 0)
        while start < n_sig and not (graded[start] == 0).all():
            start += 1
        for b0 in range(start, n_sig, c["batch_size"]):
            b1 = min(b0 + c["batch_size"], n_sig)
            print(f"grade: layer {L}, signals {b0}-{b1} of {n_sig}", flush=True)
            with h5py.File(run.examples, "r") as f:
                g = f[f"layer_{L}"]
                top_idx = g["topk_indices"][b0:b1]
                rnd_idx = g["random_indices"][b0:b1]
                labels = g["topk_interpretations"][b0:b1]
            convs, truth = [], []
            for i in range(b1 - b0):
                label = labels[i].decode() if isinstance(labels[i], bytes) else str(labels[i])
                top, rnd = top_idx[i][:N], rnd_idx[i][:N]
                shuf = list(range(N))
                random.shuffle(shuf)
                top, rnd = top[shuf], rnd[shuf]
                for j in range(0, N, G):
                    m, t = build_messages(top[j:j + G], rnd[j:j + G], label, tokens, subject_tok,
                                          system, c["paper_truncation"])
                    convs.append(m)
                    truth.append(t if label != "" else np.full(2 * G, -1))
            pred = [parse(text, 2 * G, lenient) for text in model.generate(convs)]
            with h5py.File(run.examples, "r+") as f:
                g = f[f"layer_{L}"]
                g["scoring_labels"][b0:b1] = np.array(truth).reshape(b1 - b0, -1)
                g["scoring_labels_pred"][b0:b1] = np.array(pred).reshape(b1 - b0, -1)
    run.done("grade")
