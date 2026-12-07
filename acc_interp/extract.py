"""Stage 2, extract: for every signal, its top-k and random-k (sentence, dest, src) examples.

Streams the token rows through the subject model and scores every causal pair per signal,
    score(d, s) = (x_d . u) * (x_s . v),   x = residual entering the head (ln1 output),
keeping a running top-k. Random examples are a uniform reservoir over the same pairs.
  - rotary models (gemma): u, v are rotated per position (M_d / M_s, ACC++ Appendix B)
  - models with attention biases (gpt2): b_Q / b_K add a constant offset per signal
ranking = score_attn_uniform skips pairs whose attention dest->src is below uniform, 1/(d+1).

Output examples.h5, per layer: topk_indices/topk_values, random_indices/random_values.
"""
import os

import h5py
import numpy as np


def update_reservoir(g_vals, g_meta, b_vals, b_meta, k):
    import torch
    vals = torch.cat([g_vals, b_vals], dim=1)
    meta = torch.cat([g_meta, b_meta], dim=1)
    best_vals, best_i = vals.topk(k, dim=1)
    best_meta = torch.gather(meta, 1, best_i.unsqueeze(-1).expand(-1, -1, 3))
    return best_vals, best_meta


def topk_meta(scores, k, B, C, global_idx):
    """Top-k over (B,C,C) per signal -> (vals, meta[sentence,dest,src])."""
    import torch
    n = scores.shape[-1]
    flat = scores.permute(3, 0, 1, 2).reshape(n, -1)
    vals, idx = flat.topk(k, dim=1)
    b, u, v = torch.unravel_index(idx, (B, C, C))
    meta = torch.stack([b + global_idx, u, v], dim=2)
    return vals, meta


def check_signals(path):
    """The signals file format the pipeline reads; fails early with what's missing."""
    if not os.path.exists(path):
        raise SystemExit(f"signals: {path} not found")
    with h5py.File(path, "r") as f:
        layers = [k for k in f if k.startswith("layer_")]
        if not layers:
            raise SystemExit(f"signals: {path} has no layer_<L> groups")
        for k in layers:
            g = f[k]
            missing = [d for d in ("S_U", "S_V", "metadata") if d not in g]
            if missing:
                raise SystemExit(f"signals: {k} is missing {missing}")
            n = g["S_U"].shape[0]
            if g["S_V"].shape != g["S_U"].shape or g["metadata"].shape[0] != n:
                raise SystemExit(f"signals: {k} has S_U {g['S_U'].shape}, S_V {g['S_V'].shape}, "
                                 f"metadata {g['metadata'].shape}; they must have one row per signal")
    return sorted(int(k.split("_")[1]) for k in layers)


def run(run, force=False):
    if not run.begin("extract", "extract", force):
        return
    run.require("tokenize", "extract")
    if run.cfg["circuits"]["graphs"]:
        run.require("signals", "extract")
    import torch
    from einops import einsum
    from tqdm import tqdm
    from transformer_lens import HookedTransformer
    torch.set_grad_enabled(False)

    m, ex = run.cfg["model"], run.cfg["examples"]
    LAYERS = check_signals(run.cfg["signals"])
    K, DEVICE = ex["k"], m["device"]
    attn_filter = ex["ranking"] == "score_attn_uniform"

    model = HookedTransformer.from_pretrained(m["name"], device=DEVICE)
    model.eval()
    toks_all = np.load(run.tokens)
    C, d_model, n_heads = toks_all.shape[1], model.cfg.d_model, model.cfg.n_heads
    ROTATE = model.cfg.positional_embedding_type == "rotary" if m["rotate"] == "auto" else bool(m["rotate"])
    BIAS = bool(model.b_Q.abs().max() > 0 or model.b_K.abs().max() > 0) if m["bias"] == "auto" else bool(m["bias"])
    print(f"extract: model={m['name']} rotate={ROTATE} bias={BIAS} ranking={ex['ranking']} layers={LAYERS}", flush=True)

    if ROTATE:
        from accpp_tracer.decomposition import compute_weight_pseudoinverses
        from accpp_tracer.models import get_model_config
        from accpp_tracer.rope import get_rotation_matrix
        W_Q_pinv_all, W_K_pinv_all = compute_weight_pseudoinverses(model, get_model_config(model), DEVICE)
        R = torch.stack([get_rotation_matrix(model, i, DEVICE) for i in range(C + 1)])

    # per-signal projection vectors (rot_U/rot_V, one per position) and optional bias offsets
    rot_U, rot_V, n_sig, bias_u, bias_v, sig_heads = {}, {}, {}, {}, {}, {}
    for L in tqdm(LAYERS, desc="preparing signals"):
        with h5py.File(run.cfg["signals"], "r") as f:
            g = f[f"layer_{L}"]
            S_U = torch.tensor(g["S_U"][:], device=DEVICE, dtype=torch.float32)
            S_V = torch.tensor(g["S_V"][:], device=DEVICE, dtype=torch.float32)
            heads = g["metadata"][:, 1].astype(int)
        ns = S_U.shape[0]
        n_sig[L] = ns
        sig_heads[L] = torch.from_numpy(heads).to(DEVICE)

        if ROTATE:
            ru = torch.empty(ns, C, d_model, device=DEVICE)
            rv = torch.empty(ns, C, d_model, device=DEVICE)
            W_Q_pinv, W_K_pinv = W_Q_pinv_all[L], W_K_pinv_all[L]
            group = n_heads // W_K_pinv.shape[0]
            for h in np.unique(heads):
                M_d = einsum(model.W_Q[L, h], R.transpose(1, 2), W_Q_pinv[h],
                             "dm dha, nt dha dhb, dhb dmo -> nt dm dmo")[:C]
                M_s_T = einsum(W_K_pinv[h // group].transpose(-1, -2), R,
                               model.W_K[L, h // group].transpose(-1, -2),
                               "dm dha, nt dha dhb, dhb dmo -> nt dm dmo")[:C].transpose(-1, -2)
                ids = torch.from_numpy(np.nonzero(heads == h)[0]).to(DEVICE)
                ru[ids] = einsum(M_d,   S_U[ids], "t m n, s n -> s t m")
                rv[ids] = einsum(M_s_T, S_V[ids], "t m n, s n -> s t m")
                del M_d, M_s_T
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()
            rot_U[L], rot_V[L] = ru, rv
        else:
            # no rotation: the projection vector is the same at every position
            rot_U[L] = S_U[:, None, :].expand(-1, C, -1).contiguous()
            rot_V[L] = S_V[:, None, :].expand(-1, C, -1).contiguous()

        if BIAS:
            # b_Q/b_K mapped back into residual space, then dotted with each signal -> scalar per signal
            W_Q_pinv = torch.linalg.pinv(model.W_Q[L])
            W_K_pinv = torch.linalg.pinv(model.W_K[L])
            c_d = einsum(model.b_Q[L], W_Q_pinv, "h dh, h dh dm -> h dm")
            c_s = einsum(model.b_K[L], W_K_pinv, "h dh, h dh dm -> h dm")
            heads_t = torch.from_numpy(heads).to(DEVICE)
            bias_u[L] = einsum(c_d[heads_t], S_U, "s dm, s dm -> s").view(1, 1, -1)
            bias_v[L] = einsum(c_s[heads_t], S_V, "s dm, s dm -> s").view(1, 1, -1)
    print(f"extract: {sum(n_sig.values())} signals, {len(toks_all)} rows", flush=True)

    top_vals = {L: torch.full((n_sig[L], K), -float("inf"), device=DEVICE) for L in LAYERS}
    top_meta = {L: torch.zeros((n_sig[L], K, 3), dtype=torch.long, device=DEVICE) for L in LAYERS}
    rnd_vals = {L: torch.full((n_sig[L], K), -float("inf"), device=DEVICE) for L in LAYERS}
    rnd_meta = {L: torch.zeros((n_sig[L], K, 3), dtype=torch.long, device=DEVICE) for L in LAYERS}

    hooks = {f"blocks.{L}.ln1.hook_normalized" for L in LAYERS}
    if attn_filter:
        hooks |= {f"blocks.{L}.attn.hook_pattern" for L in LAYERS}
    causal = torch.tril(torch.ones(C, C, device=DEVICE)).view(1, C, C, 1)
    uniform = 1.0 / torch.arange(1, C + 1, device=DEVICE).view(1, C, 1, 1)   # dest at position d sees d+1 tokens
    gen = torch.Generator(device=DEVICE).manual_seed(ex["seed"])

    if len(toks_all) == 0:
        raise SystemExit("extract: the corpus has no token rows (fewer tokens than corpus.window?)")
    bs = ex["batch_size"]
    global_idx = 0
    for b0 in tqdm(range(0, len(toks_all), bs), desc="streaming corpus"):
        toks = torch.from_numpy(toks_all[b0:b0 + bs].astype(np.int64)).to(DEVICE)
        B = toks.shape[0]
        _, cache = model.run_with_cache(toks, names_filter=lambda n: n in hooks,
                                        remove_batch_dim=False, return_type=None)  # skip logits
        for L in LAYERS:
            x = cache[f"blocks.{L}.ln1.hook_normalized"]
            for c0 in range(0, n_sig[L], ex["sig_chunk"]):
                c1 = min(c0 + ex["sig_chunk"], n_sig[L])
                u = einsum(x, rot_U[L][c0:c1], "b t m, s t m -> b t s")
                v = einsum(x, rot_V[L][c0:c1], "b t m, s t m -> b t s")
                if BIAS:
                    u = u + bias_u[L][:, :, c0:c1]
                    v = v + bias_v[L][:, :, c0:c1]
                scores = einsum(u, v, "b u s, b v s -> b u v s") * causal
                if attn_filter:   # (B, dest, src, sig) attention of each signal's head
                    pat = cache[f"blocks.{L}.attn.hook_pattern"][:, sig_heads[L][c0:c1]].permute(0, 2, 3, 1)
                    scores = scores.masked_fill(pat < uniform, -float("inf"))
                bv, bm = topk_meta(scores, K, B, C, global_idx)
                top_vals[L][c0:c1], top_meta[L][c0:c1] = update_reservoir(
                    top_vals[L][c0:c1], top_meta[L][c0:c1], bv, bm, K)

                rnd = torch.rand(B, C, C, c1 - c0, device=DEVICE, generator=gen) * causal
                rv_, rm = topk_meta(rnd, K, B, C, global_idx)
                rnd_vals[L][c0:c1], rnd_meta[L][c0:c1] = update_reservoir(
                    rnd_vals[L][c0:c1], rnd_meta[L][c0:c1], rv_, rm, K)
        global_idx += B

    tmp = run.examples + ".tmp"
    with h5py.File(tmp, "w") as f:
        for L in LAYERS:
            g = f.create_group(f"layer_{L}")
            g.create_dataset("topk_values", data=top_vals[L].cpu().numpy())
            g.create_dataset("topk_indices", data=top_meta[L].cpu().numpy())
            g.create_dataset("random_values", data=rnd_vals[L].cpu().numpy())
            g.create_dataset("random_indices", data=rnd_meta[L].cpu().numpy())
    os.replace(tmp, run.examples)
    print(f"extract: saved {run.examples} ({sum(n_sig.values())} signals, {global_idx} rows)", flush=True)
    run.done("extract", signals=sum(n_sig.values()), rows=global_idx)
