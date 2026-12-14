"""Stage jlens (optional, jlens.enabled): read every signal as words with the J-lens.

The model's output layer (final norm, then the unembedding) turns its last residual vector into a
score for every word. The J-lens uses it on a vector from a middle layer L, after translating that
vector to a late target layer with J_L, the average Jacobian of the residual stream:

    J_L = mean over documents, source positions t >= skip_first and target positions t' >= t
          of  d h_target[t'] / d h_L[t]          (h_L = residual stream entering block L)
    read(v, L) = W_U . ln_final(J_L v)           (layers >= target: J = I, the plain logit lens)

with target = n_layers - 2. J is fitted once on the run's corpus (jlens.pt, reused while the fit
settings stay the same; or give jlens.lens to reuse one from another run).

Words are ranked among a dictionary: the jlens.dict_size most frequent tokens of the tokenized
corpus plus jlens.words (dict_size 0 = the whole vocabulary). Rank 1 = the word read highest.

For each signal, both of its sides (S_U, destination; S_V, source) in both signs (a signal's sign
is arbitrary), read at two layers:
  down - the downstream head's layer, where the head reads the signal
  up   - the upstream node's layer, where it is written (an embedding node: layer 0)
When the run was built from circuits (circuits.prompts), also, on the traced prompt:
  resid - the residual stream entering those layers, at the signal's destination and source tokens
  out   - the downstream head's output from the source token, OV . x_S (what the head writes into
          the residual when it attends there), read entering the next layer

Writes jlens.json (everything) and jlens.csv (one row per signal: the signal's own side, + sign,
read downstream; and the head output).
"""
import csv
import json
import os

import h5py
import numpy as np

from .circuits import node, read_prompts, token_positions


def fit(model, docs, target, skip, batch):
    """docs: list of 1-D token tensors. Returns J (target, d, d): J[L][i, j] = d h_target_i / d h_L_j."""
    import torch
    from tqdm import tqdm
    dev, d = model.cfg.device, model.cfg.d_model
    J = torch.zeros(target, d, d, device=dev)
    n_pairs, saved = 0, {}

    def keep(x, hook):
        L = hook.layer()
        if L == 0:                                   # weights are frozen: the graph starts here
            x = x.detach().requires_grad_(True)
        else:
            x.retain_grad()
        saved[L] = x
        return x

    hooks = [(f"blocks.{L}.hook_resid_pre", keep) for L in range(target)]
    with torch.enable_grad():
        for toks in tqdm(docs, desc="jlens: fitting J"):
            T = toks.shape[0]
            n_pairs += sum(T - t for t in range(skip, T))
            for i0 in range(0, d, batch):
                idx = torch.arange(i0, min(i0 + batch, d), device=dev)
                # copy b of the document backpropagates output dimension idx[b], summed over target
                # positions; causality keeps only t' >= t
                out = model.run_with_hooks(toks.to(dev)[None].expand(len(idx), -1), fwd_hooks=hooks,
                                           stop_at_layer=target)
                out.gather(2, idx.view(-1, 1, 1).expand(-1, T, 1)).sum().backward()
                for L in range(target):
                    J[L, idx] += saved[L].grad[:, skip:].sum(1)
                saved.clear()
    return J / n_pairs


def fit_docs(model, corpus_cfg, n, seq_len):
    """The first n corpus documents with at least seq_len tokens (with the model's <bos>), cut to seq_len."""
    from .corpus import load_corpus
    docs = []
    for doc in load_corpus(corpus_cfg):
        t = model.to_tokens(doc[corpus_cfg["column"]])[0]
        if len(t) >= seq_len:
            docs.append(t[:seq_len])
            if len(docs) == n:
                break
    if not docs:
        raise SystemExit(f"jlens: no corpus document has {seq_len} tokens; lower jlens.seq_len")
    if len(docs) < n:
        print(f"jlens: only {len(docs)} documents have {seq_len} tokens (asked for {n})", flush=True)
    return docs


def lens(run, model):
    """J and its target layer: from jlens.lens, or this run's jlens.pt if fitted with the same settings,
    or fitted now (and saved to jlens.pt)."""
    import torch
    c = run.cfg["jlens"]
    target = model.cfg.n_layers - 2
    want = dict(model=run.cfg["model"]["name"], corpus=run.cfg["corpus"]["name"], target_layer=target,
                **{k: c[k] for k in ("n_docs", "seq_len", "skip_first")})
    path = run.path(c["lens"]) if c["lens"] else run.path("jlens.pt")
    if os.path.exists(path):
        saved = torch.load(path, map_location=model.cfg.device)
        meta = {k: saved.get(k) for k in want}
        if c["lens"]:
            if meta["model"] not in (None, want["model"]) or saved["J"].shape[1] != model.cfg.d_model:
                raise SystemExit(f"jlens: {path} was fitted on {meta['model']}, not {want['model']}")
            print(f"jlens: using the lens in {path}", flush=True)
            return saved["J"], saved["target_layer"]
        if meta == want:
            print(f"jlens: reusing {path}", flush=True)
            return saved["J"], saved["target_layer"]
    elif c["lens"]:
        raise SystemExit(f"jlens: lens file {path} not found")
    docs = fit_docs(model, run.cfg["corpus"], c["n_docs"], c["seq_len"])
    J = fit(model, docs, target, c["skip_first"], c["batch"])
    torch.save(dict(J=J.cpu(), **want, n_fitted=len(docs)), path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"jlens: fitted J on {len(docs)} documents (layers 0-{target - 1} -> {target}), saved {path}", flush=True)
    return J, target


def head_out(model, v_cache, L, h, pos):
    """OV . x_S: what head (L, h) adds to the residual when it attends to position pos.
    v_cache[L]: hook_v of layer L, (positions, heads or key-value heads, d_head)."""
    v = v_cache[L][pos]
    o = v[h * v.shape[0] // model.cfg.n_heads] @ model.blocks[L].attn.W_O[h]
    post = getattr(model.blocks[L], "ln1_post", None)   # gemma-2 normalizes attention output before adding it
    return o * post.w if post is not None and hasattr(post, "w") else o


def dictionary(model, tokens_path, size, words):
    """Token ids words are ranked among, and {word: id} for the tracked words."""
    import torch
    tok = model.tokenizer
    ids = {}
    for w in words:
        t = model.to_tokens(w, prepend_bos=False)[0].tolist()
        if len(t) != 1:
            raise SystemExit(f"jlens: word {w!r} is {len(t)} tokens; give single tokens (often with a leading space)")
        ids[w] = t[0]
    if not size:
        return torch.arange(model.cfg.d_vocab, device=model.cfg.device), ids
    counts = np.bincount(np.load(tokens_path).ravel(), minlength=model.cfg.d_vocab)
    counts[[t for t in (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) if t is not None]] = 0
    keep = set(np.argsort(-counts, kind="stable")[:size].tolist()) | set(ids.values())
    return torch.tensor(sorted(keep), device=model.cfg.device), ids


class Reader:
    def __init__(self, model, J, target, vocab, words, k):
        self.model, self.J, self.target, self.vocab, self.words, self.k = model, J, target, vocab, words, k
        self.col = {w: int((vocab == t).nonzero()[0, 0]) for w, t in words.items()}

    def logits(self, V, L, chunk=256):
        """Rows of V (directions at layer L) -> scores over the dictionary."""
        import torch
        V = V.to(self.J.device, torch.float32)
        if L < self.target:
            V = V @ self.J[L].T
        out = [(self.model.ln_final(V[c:c + chunk, None])[:, 0] @ self.model.W_U)[:, self.vocab]
               for c in range(0, len(V), chunk)]
        return torch.cat(out)

    def reading(self, lg):
        """One row of scores -> top words and the tracked words' ranks."""
        tok = self.model.tokenizer
        return dict(top=[tok.decode([int(self.vocab[j])]) for j in lg.topk(self.k).indices.tolist()],
                    ranks={w: int((lg > lg[c]).sum()) + 1 for w, c in self.col.items()})

    def lens_name(self, L):
        return "J-lens" if L < self.target else "logit lens"


def prompt_caches(run, model):
    """prompt_id -> (tokens, token label -> position, residual entering every layer (layers, positions, d),
    hook_v per layer)."""
    import torch
    c = run.cfg["circuits"]
    out = {}
    for pid, _, prompt in read_prompts(c["prompts"], c["graphs"]):
        if isinstance(prompt, str):
            kw = {} if c["prepend_bos"] is None else {"prepend_bos": c["prepend_bos"]}
            toks = model.to_tokens(prompt, **kw)[0]
        else:
            toks = torch.tensor(prompt, device=model.cfg.device)
        _, cache = model.run_with_cache(toks[None], names_filter=lambda h: h.endswith(("hook_resid_pre", "attn.hook_v")))
        n = model.cfg.n_layers
        out[pid] = (toks, token_positions(model, toks), torch.stack([cache[f"blocks.{L}.hook_resid_pre"][0] for L in range(n)]),
                    [cache[f"blocks.{L}.attn.hook_v"][0] for L in range(n)])
    return out


def short(s):
    try:
        n = node(s)
    except Exception:
        return s
    return f"AH({n[0]},{n[1]})" if isinstance(n[1], int) else f"{n[1]}({n[0]})"


def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def run(run, force=False):
    c = run.cfg["jlens"]
    if not c["enabled"]:
        print("jlens: off (set jlens.enabled: true to read every signal with the J-lens)", flush=True)
        return
    if not run.begin("jlens", "jlens", force):
        return
    if run.cfg["circuits"]["graphs"]:
        run.require("signals", "jlens")
    if c["dict_size"]:
        run.require("tokenize", "jlens (its word list comes from the tokenized corpus)")
    import torch
    from tqdm import tqdm
    from transformer_lens import HookedTransformer
    torch.set_grad_enabled(False)
    m = run.cfg["model"]
    model = HookedTransformer.from_pretrained(m["name"], device=m["device"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    vocab, words = dictionary(model, run.tokens, c["dict_size"], c["words"])
    J, target = lens(run, model)
    R = Reader(model, J.to(m["device"]), target, vocab, words, c["top"])
    caches = prompt_caches(run, model) if run.cfg["circuits"]["graphs"] else {}

    out = []
    with h5py.File(run.cfg["signals"], "r") as f:
        for name in tqdm(sorted(f, key=lambda k: int(k.split("_")[1])), desc="jlens: reading signals"):
            g, L = f[name], int(name.split("_")[1])
            meta = g["metadata"][:]
            edges = g["edges"][:] if "edges" in g else None
            etype = g["edge_type"][:] if "edge_type" in g else None
            ups = [max(int(r[4]), 0) for r in meta]           # an embedding node (-1): the layer-0 residual
            S = {side: torch.tensor(g[side][:]) for side in ("S_U", "S_V")}
            lg = {(side, "down"): R.logits(S[side], L) for side in S}
            for U in sorted(set(ups)):                         # upstream layers vary within a group
                rows = [i for i, u in enumerate(ups) if u == U]
                for side in S:
                    lg.setdefault((side, "up"), {})
                    for i, x in zip(rows, R.logits(S[side][rows], U)):
                        lg[(side, "up")][i] = x
            for i in range(len(meta)):
                up, down = (_s(edges[i][0]), _s(edges[i][1])) if edges is not None else ("", "")
                kind = _s(etype[i]).strip() if etype is not None else ""
                layers = dict(down=L, up=ups[i])
                row = dict(layer=L, index=i, prompt_id=int(meta[i][0]), head=int(meta[i][1]),
                           edge=f"{short(up)} -> {short(down)}" if up else "", source=up, destination=down,
                           type={"d": "dest", "s": "src"}.get(kind, kind),
                           views={v: dict(layer=X, lens=R.lens_name(X)) for v, X in layers.items()}, read={})
                for v in layers:
                    for side in S:
                        x = lg[(side, v)][i]
                        row["read"].setdefault(v, {})[side] = dict(pos=R.reading(x), neg=R.reading(-x))
                pid, dpos, spos = int(meta[i][0]), int(meta[i][2]), int(meta[i][3])
                if pid in caches:
                    toks, labels, resid, vs = caches[pid]
                    dn = node(down)
                    for pos, lab in ((dpos, dn[2]), (spos, dn[3])):    # the node names the tokens at these positions
                        if labels.get(lab) != pos:
                            raise SystemExit(f"jlens: signal {L}/{i}: token {lab!r} is not at position {pos} of prompt {pid}")
                    tok = model.tokenizer
                    row["resid"] = {v: {where: dict(token=tok.decode([int(toks[pos])]),
                                                    **R.reading(R.logits(resid[X, pos][None], X)[0]))
                                        for where, pos in (("dest", dpos), ("src", spos))}
                                    for v, X in layers.items()}
                    if isinstance(dn[1], int):                  # the downstream node is a head
                        o, Lw = head_out(model, vs, dn[0], dn[1], spos), dn[0] + 1
                        x = R.logits(o[None], Lw)[0]
                        row["out"] = dict(layer=Lw, lens=R.lens_name(Lw), pos=R.reading(x), neg=R.reading(-x))
                out.append(row)

    data = dict(model=m["name"], target_layer=target, dict_size=len(vocab), words=list(words), top=c["top"], signals=out)
    with open(run.path("jlens.json") + ".tmp", "w") as fo:
        json.dump(data, fo)
    os.replace(run.path("jlens.json") + ".tmp", run.path("jlens.json"))
    write_csv(run.path("jlens.csv"), data)
    print(f"jlens: {len(out)} signals read (ranks among {len(vocab)} words, J target layer {target}); "
          f"wrote {run.path('jlens.json')} and {run.path('jlens.csv')}", flush=True)
    run.done("jlens", signals=len(out))


def write_csv(path, data):
    words = data["words"]
    rows = []
    for s in data["signals"]:
        side = {"dest": "S_U", "src": "S_V"}.get(s["type"], "S_U")
        r = s["read"]["down"][side]["pos"]
        row = dict(layer=s["layer"], index=s["index"], prompt_id=s["prompt_id"], source=s["source"],
                   destination=s["destination"], side=s["type"], read_at=s["views"]["down"]["layer"],
                   signal_top=" | ".join(r["top"]), **{f"signal_rank_{w.strip()}": r["ranks"][w] for w in words})
        o = s.get("out")
        row.update(head_output_top=" | ".join(o["pos"]["top"]) if o else "",
                   **{f"head_output_rank_{w.strip()}": o["pos"]["ranks"][w] if o else "" for w in words})
        rows.append(row)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["layer", "index"])
        w.writeheader()
        w.writerows(rows)
