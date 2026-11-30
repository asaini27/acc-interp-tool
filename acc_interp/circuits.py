"""Stage 0, signals: ACC++ circuit graphs -> the signals file the rest of the pipeline reads.

A traced graph stores only one side of each edge's signal (destination or source), and no record
of the prompt it was traced on. So for every graph we rerun the model on its prompt, map each node's
token labels to positions (the tracer's own labeling: " Daniel", then " Daniel (1)" for the second
occurrence), and ask the tracer for the edge's (S_U, S_V) pair: the primary side projected onto the
singular vectors the edge used, and the other side through the head's QK matrix
(Tracer.extract_edge_signal_pair_autointerp). Both are scaled to unit length.

Output: signals.h5, one group per downstream layer, in the format of the ACC++ autointerp code:
S_U, S_V, metadata (prompt_id, head, dest pos, src pos, upstream layer, upstream component, upstream
src pos), edge_type, edges (upstream node, downstream node, key).
"""
import ast
import json
import os
from collections import defaultdict

import h5py
import numpy as np


def load_graph(path):
    import networkx as nx
    if path.endswith(".graphml"):
        return nx.read_graphml(path, force_multigraph=True)
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)


def node(n):
    """A graph node as a tuple: graphml stores it as its string form."""
    return ast.literal_eval(n) if isinstance(n, str) else tuple(n)


def token_positions(model, tokens):
    """Token label -> position, exactly as the tracer labels nodes."""
    pos, seen = {}, defaultdict(int)
    for i, t in enumerate(tokens.tolist()):
        s = model.tokenizer.decode(t)
        pos[f"{s} ({seen[s]})" if seen[s] else s] = i
        seen[s] += 1
    return pos


def graph_signals(model, tracer, graph, tokens, prompt_id, flavor):
    """All (layer, S_U, S_V, metadata row, edge type, edge) of one circuit; tokens: 1-D tensor."""
    from accpp_tracer.signals import component_label_to_id
    _, cache = model.run_with_cache(tokens[None])
    pos = token_positions(model, tokens)
    out = []
    for up, down, key, data in graph.edges(keys=True, data=True):
        if "svs_used" not in data:          # seed edges into the logit carry no signal
            continue
        (dl, dh, dd, ds), (ul, uc, ud, us) = node(down), node(up)
        cid = component_label_to_id(uc, model.cfg.n_heads)
        try:
            p = [pos[x] for x in (dd, ds, ud, us)]
        except KeyError as e:
            raise SystemExit(f"signals: prompt {prompt_id}: node token {e} is not in the prompt's tokens. "
                             f"Is this the prompt the graph was traced on (and circuits.prepend_bos the same)?")
        svs = ast.literal_eval(data["svs_used"]) if isinstance(data["svs_used"], str) else list(data["svs_used"])
        args = (cache, 0, dl, dh, p[0], p[1], ul, cid, p[2], p[3], data["type"], svs)
        if hasattr(tracer, "extract_edge_signal_pair_autointerp"):       # accpp-tracer >= 0.3
            u, v = tracer.extract_edge_signal_pair_autointerp(*args, flavor=flavor)
        else:                                                            # earlier releases
            u, v = tracer.extract_edge_signal(*args)
        u, v = u / u.norm(), v / v.norm()
        out.append((dl, u.cpu().numpy(), v.cpu().numpy(), [prompt_id, dh, p[0], p[1], ul, cid, p[3]],
                    data["type"], (str(up), str(down), int(key))))
    return out


def save(rows, path):
    by_layer = defaultdict(list)
    for r in rows:
        by_layer[r[0]].append(r)
    dt = np.dtype([("u", h5py.string_dtype(encoding="utf-8")), ("v", h5py.string_dtype(encoding="utf-8")), ("key", "i4")])
    with h5py.File(path + ".tmp", "w") as f:
        for L in sorted(by_layer):
            rs = by_layer[L]
            g = f.create_group(f"layer_{L}")
            g.create_dataset("S_U", data=np.stack([r[1] for r in rs]).astype(np.float32))
            g.create_dataset("S_V", data=np.stack([r[2] for r in rs]).astype(np.float32))
            g.create_dataset("metadata", data=np.array([r[3] for r in rs], dtype=np.int32))
            g.create_dataset("edge_type", data=np.array([r[4] for r in rs], dtype="S1"))
            g.create_dataset("edges", data=np.array([r[5] for r in rs], dtype=dt))
    os.replace(path + ".tmp", path)
    return {L: len(v) for L, v in by_layer.items()}


def read_prompts(path, graph_dir):
    """prompts .jsonl -> [(prompt_id, graph path, text or token ids)], in file order."""
    items = []
    with open(path) as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            g = os.path.join(graph_dir, d["graph"])
            if not os.path.exists(g):
                raise SystemExit(f"signals: {path} line {n + 1}: graph {g} not found")
            if ("prompt" in d) == ("tokens" in d):
                raise SystemExit(f"signals: {path} line {n + 1}: give exactly one of 'prompt' or 'tokens'")
            items.append((int(d.get("prompt_id", n)), g, d.get("prompt", d.get("tokens"))))
    return items


def make_tracer(model):
    from accpp_tracer import Tracer
    return Tracer(model, device=str(model.cfg.device))


def run(run, force=False):
    c = run.cfg["circuits"]
    if not c["graphs"]:
        return                                   # the config gives a signals file directly
    if not run.begin("signals", "signals", force):
        return
    import torch
    from tqdm import tqdm
    from transformer_lens import HookedTransformer
    torch.set_grad_enabled(False)
    m = run.cfg["model"]
    items = read_prompts(c["prompts"], c["graphs"])
    model = HookedTransformer.from_pretrained(m["name"], device=m["device"])
    model.eval()
    tracer = make_tracer(model)
    rows = []
    for pid, path, prompt in tqdm(items, desc="circuits"):
        if isinstance(prompt, str):
            kw = {} if c["prepend_bos"] is None else {"prepend_bos": c["prepend_bos"]}
            tokens = model.to_tokens(prompt, **kw)[0]
        else:
            tokens = torch.tensor(prompt, device=model.cfg.device)
        rows += graph_signals(model, tracer, load_graph(path), tokens, pid, c["flavor"])
    if not rows:
        raise SystemExit("signals: no edges with signals found in the graphs")
    counts = save(rows, run.cfg["signals"])
    print(f"signals: {len(items)} circuits -> {len(rows)} signals in {len(counts)} layers, saved {run.cfg['signals']}", flush=True)
    run.done("signals", circuits=len(items), signals=len(rows))
