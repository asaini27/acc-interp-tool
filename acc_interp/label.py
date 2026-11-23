"""Stage 3, label: an LLM reads each signal's top examples and writes one English label.

Each example is its token row with the destination token in << >> and the source in [[ ]].
Layers can be split over several jobs (--task i --ntasks n); each layer is written to
labels/layer_<L>.h5 and marked done on its own, so a rerun skips finished layers.
"""
import os
import random
import re

import h5py
import numpy as np

from .config import layers_in

PROMPT = os.path.join(os.path.dirname(__file__), "prompts", "label.txt")


def mark(tokenizer, row, dest, src):
    tokens = [tokenizer.decode(int(t)) for t in row]
    tokens[src] = f"[[{tokens[src]}]]"
    tokens[dest] = f"<<{tokens[dest]}>>"
    return "".join(tokens)


def build_prompt(examples, tokens, subject_tok, chat_tok, system):
    lines = [f"- {mark(subject_tok, tokens[s], d, v)!r}" for s, d, v in examples]
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": "Text examples:\n\n" + "\n".join(lines)}]
    return chat_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def extract_label(text, reasoning=True):
    if reasoning:
        if "</think>" not in text:
            return None                      # ran out of tokens while thinking
        text = text.split("</think>")[-1]
    text = text.strip()
    if re.search(r"no\s+valid\s+interpretation\s+found", text, re.IGNORECASE):
        return "no valid interpretation found"
    m = re.search(r"\[interpretation\]:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if lines:
        m = re.match(r"^\[.*?\]:\s*(.*)", lines[-1])
        if m:
            return m.group(1).strip()
    return text


def fp8_check(model_id):
    import torch
    if "fp8" in model_id.lower() and torch.cuda.is_available():
        cc = torch.cuda.get_device_capability()
        if cc < (8, 9):
            raise SystemExit(f"label: {model_id} is FP8, which needs a GPU of compute capability >= 8.9 "
                             f"(this one is {cc[0]}.{cc[1]}). Ask for an L40/H100-class GPU.")


def run(run, task=1, ntasks=1, force=False):
    run.require("extract", "label")
    c = run.cfg["labeler"]
    todo = layers_in(run.examples)[task - 1::ntasks]
    todo = [L for L in todo if run.begin(f"label_{L}", "label", force)]
    if not todo:
        return
    fp8_check(c["model"])
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    import torch
    torch.manual_seed(c["seed"])
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    system = open(c["prompt"] or PROMPT).read()
    tokens = np.load(run.tokens, mmap_mode="r")
    subject_tok = AutoTokenizer.from_pretrained(run.tokenizer)
    chat_tok = AutoTokenizer.from_pretrained(c["model"])
    llm = LLM(model=c["model"], tensor_parallel_size=c["tensor_parallel"], seed=c["seed"], **c["vllm"])
    sampling = SamplingParams(temperature=c["temperature"], max_tokens=c["max_tokens"],
                              stop=["\n\nText examples"], seed=c["seed"])
    os.makedirs(run.labels_dir, exist_ok=True)

    for L in todo:
        with h5py.File(run.examples, "r") as f:
            idx = f[f"layer_{L}"]["topk_indices"][:, :c["n_examples"]]
        labels, raw = [], []
        for b0 in range(0, len(idx), c["batch_size"]):
            print(f"label: layer {L}, signals {b0}-{min(b0 + c['batch_size'], len(idx))} of {len(idx)}", flush=True)
            prompts = [build_prompt(ex, tokens, subject_tok, chat_tok, system) for ex in idx[b0:b0 + c["batch_size"]]]
            for out in llm.generate(prompts, sampling):
                text = out.outputs[0].text
                lab = extract_label(text, c["reasoning"])
                labels.append(lab if lab is not None else "")
                raw.append(text)
        dt = h5py.string_dtype(encoding="utf-8")
        path = os.path.join(run.labels_dir, f"layer_{L}.h5")
        with h5py.File(path + ".tmp", "w") as f:
            f.create_dataset("topk_interpretations", data=labels, dtype=dt)
            f.create_dataset("topk_raw_answers", data=raw, dtype=dt)
        os.replace(path + ".tmp", path)
        n = sum(bool(x.strip()) for x in labels)
        print(f"label: layer {L} done, {n}/{len(labels)} signals got a label", flush=True)
        run.done(f"label_{L}", labeled=n, signals=len(labels))


def merge(run):
    """Copy every layer's labels into examples.h5 (grading reads them from there)."""
    layers = layers_in(run.examples)
    missing = [L for L in layers if run.status(f"label_{L}") != "done"]
    if missing:
        raise SystemExit(f"grade: layers {missing} are not labeled yet (rerun the label stage)")
    with h5py.File(run.examples, "r+") as fa:
        for L in layers:
            with h5py.File(os.path.join(run.labels_dir, f"layer_{L}.h5"), "r") as fs:
                ga = fa[f"layer_{L}"]
                for name in ("topk_interpretations", "topk_raw_answers"):
                    data = fs[name][:]
                    if len(data) != ga["topk_indices"].shape[0]:
                        raise SystemExit(f"layer {L}: {len(data)} labels for {ga['topk_indices'].shape[0]} signals")
                    if name in ga:
                        del ga[name]
                    ga.create_dataset(name, data=data)
