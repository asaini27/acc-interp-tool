"""
Stage `signals`: an ACC++ circuit graph + its prompt -> signals.h5.
Runs on the GPT-2 IOI test circuit (tests/data/circuit_gpt2, made by make_circuit.py).
"""
import json
import os

import h5py
import networkx as nx
import numpy as np
import pytest

from acc_interp import circuits
from conftest import CIRCUIT, make_run

pytest.importorskip("accpp_tracer")
GRAPH = nx.read_graphml(os.path.join(CIRCUIT, "ioi.graphml"), force_multigraph=True)
PROMPT = json.loads(open(os.path.join(CIRCUIT, "prompts.jsonl")).readline())
SIGNAL_EDGES = [(u, v, d) for u, v, d in GRAPH.edges(data=True) if "svs_used" in d]


def read(run):
    """signals.h5 -> one dict per signal."""
    out = []
    with h5py.File(run.cfg["signals"], "r") as f:
        for name, g in f.items():
            for i in range(len(g["S_U"])):
                up, down, key = g["edges"][i]
                out.append(dict(group=name, S_U=g["S_U"][i], S_V=g["S_V"][i], meta=g["metadata"][i],
                                type=g["edge_type"][i].decode(), up=up.decode(), down=down.decode()))
    return out


def test_one_signal_per_signal_edge(signals_run):
    sig = read(signals_run)
    assert len(sig) == len(SIGNAL_EDGES) == 118
    assert sorted((s["up"], s["down"]) for s in sig) == sorted((u, v) for u, v, _ in SIGNAL_EDGES)


def test_grouped_by_downstream_layer(signals_run):
    for s in read(signals_run):
        assert s["group"] == f"layer_{circuits.node(s['down'])[0]}"


def test_vectors_are_unit_length_and_model_sized(signals_run):
    for s in read(signals_run):
        for side in ("S_U", "S_V"):
            assert s[side].shape == (768,) and s[side].dtype == np.float32
            assert abs(np.linalg.norm(s[side]) - 1) < 1e-4


def test_edge_type_matches_the_graph(signals_run):
    types = {(u, v): d["type"] for u, v, d in SIGNAL_EDGES}
    for s in read(signals_run):
        assert s["type"] == types[(s["up"], s["down"])]


def test_metadata_points_at_the_right_tokens(signals_run):
    """metadata = [prompt_id, head, dest pos, src pos, upstream layer, upstream component, upstream src pos];
    each position must hold the token the node's label names."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    tokens = [tok.bos_token_id] + tok(PROMPT["prompt"])["input_ids"]       # gpt2-small prepends <|endoftext|>
    def at(p):
        return tok.decode(tokens[p])
    for s in read(signals_run):
        pid, head, dpos, spos, ul, _, uspos = s["meta"]
        dl, dh, dd, ds = circuits.node(s["down"])
        u = circuits.node(s["up"])
        assert (pid, head, ul) == (0, dh, u[0])
        for pos, label in ((dpos, dd), (spos, ds), (uspos, u[3])):
            assert label.split(" (")[0] == at(pos)      # " John (1)" is the second " John"


def test_primary_side_matches_acc(signals_run):
    """Retrace with ACC++ asking it to keep each edge's signal; the side the edge type names
    (S_U for 'd', S_V for 's') must be the same direction we rebuilt."""
    import torch
    from transformer_lens import HookedTransformer
    torch.set_grad_enabled(False)
    model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
    G = circuits.make_tracer(model).trace(PROMPT["prompt"], answer_token=PROMPT["answer"], wrong_token=PROMPT["wrong"],
                                         seeding=PROMPT["seeding"], signals="rotated_normalized")
    acc = {(str(u), str(v)): d["signal"].cpu().numpy() for u, v, d in G.edges(data=True) if "signal" in d}
    sig = read(signals_run)
    assert len(acc) == len(sig)
    for s in sig:
        a = acc[(s["up"], s["down"])]
        ours = s["S_U"] if s["type"] == "d" else s["S_V"]
        assert np.dot(a, ours) / np.linalg.norm(a) > 0.999, (s["up"], s["down"])


def test_second_run_is_skipped(signals_run, capsys):
    before = os.path.getmtime(signals_run.cfg["signals"])
    circuits.run(signals_run)
    assert "already done, skipping" in capsys.readouterr().out
    assert os.path.getmtime(signals_run.cfg["signals"]) == before


def test_wrong_prompt_is_caught(tmp_path):
    """A graph paired with a prompt it wasn't traced on: clear error, no signals file."""
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"graph": "ioi.graphml", "prompt": "When Anna and Bob went to the park, Bob gave a ball to"}) + "\n")
    run = make_run(tmp_path / "run", circuits={"prompts": str(prompts)})
    with pytest.raises(SystemExit, match="is not in the prompt's tokens"):
        circuits.run(run)
    assert not os.path.exists(run.cfg["signals"])
