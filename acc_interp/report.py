"""report: one self-contained HTML page (report.html) with a random sample of interpretable and
not-interpretable signals, each with its label, the judge's verdict and the examples it saw, and
the J-lens readings when the jlens stage ran."""
import json
import os

import h5py
import numpy as np

from .score import _s, judge_stats

TEMPLATE = os.path.join(os.path.dirname(__file__), "report_template.html")


def node(s):
    """ACC++ node string -> (short, full) name; (2, 5, ' A', ' B') -> 'AH(2,5)'. Unreadable -> as is."""
    import ast
    try:
        n = ast.literal_eval(s)
    except Exception:
        return s, s
    q = json.dumps
    if isinstance(n[1], int):
        return f"AH({n[0]},{n[1]})", f"AH({n[0]}, {n[1]}, {q(n[2])}, {q(n[3])})"
    return f"{n[1]}({n[0]})", f"{n[1]}({n[0]}, {q(n[2])})"


def snippet(tok, toks, sent, dest, src, score):
    return dict(sent=int(sent), tokens=[tok.decode([int(t)]) for t in toks[sent]],
                dest=int(dest), src=int(src), score=score)


def run(run, examples=None):
    from transformers import AutoTokenizer
    cfg = run.cfg
    examples = examples or run.examples
    N, per = cfg["grader"]["n_examples"], cfg["report"]["per_group"]
    stats = judge_stats(examples, cfg["score"]["alpha"])
    testable = sorted(k for k, v in stats.items() if v is not None)
    n_pass = sum(stats[k]["pass"] for k in testable)
    rng = np.random.default_rng(cfg["report"]["seed"])
    picked = []
    for want in (True, False):
        ks = [k for k in testable if stats[k]["pass"] == want]
        sel = rng.choice(len(ks), size=min(per, len(ks)), replace=False)
        picked += sorted(ks[j] for j in sel)

    toks = np.load(run.tokens, mmap_mode="r")
    tok = AutoTokenizer.from_pretrained(run.tokenizer)
    signals = []
    with h5py.File(examples, "r") as f, h5py.File(cfg["signals"], "r") as fs:
        for L, i in picked:
            g, gs = f[f"layer_{L}"], fs[f"layer_{L}"]
            src, dst = (_s(gs["edges"][i][0]), _s(gs["edges"][i][1])) if "edges" in gs else ("?", "?")
            side = _s(gs["edge_type"][i]).strip() if "edge_type" in gs else ""
            top_idx, top_val = g["topk_indices"][i][:N], g["topk_values"][i][:N]
            signals.append(dict(
                layer=L, index=i, head=int(gs["metadata"][i][1]), prompt_id=int(gs["metadata"][i][0]),
                type={"d": "dest", "s": "src"}.get(side, side),
                src=node(src)[0], dst=node(dst)[0], src_full=node(src)[1], dst_full=node(dst)[1],
                label=_s(g["topk_interpretations"][i]), judge=stats[(L, i)],
                top=[snippet(tok, toks, s, d, v, float(val)) for (s, d, v), val in zip(top_idx, top_val)],
                random=[snippet(tok, toks, s, d, v, None) for s, d, v in g["random_indices"][i][:N]]))

    ranking = {"score": "highest score u[dest]·v[src]",
               "score_attn_uniform": "highest score u[dest]·v[src], skipping pairs where attention dest→src < 1/(d+1)"}
    title = f"{cfg['model']['name']}: {os.path.basename(cfg['corpus']['name'].rstrip('/'))}, {cfg['grader']['model'].split('/')[-1]} judge"
    note = f"Top {N} = {ranking[cfg['examples']['ranking']]}. Labeler {cfg['labeler']['model'].split('/')[-1]}."
    data = dict(title=title, note=note, testable=len(testable), n_pass=n_pass, signals=signals)
    jpath = run.path("jlens.json")
    if os.path.exists(jpath) and run.status("jlens") == "done":
        with open(jpath) as f:
            jl = json.load(f)
        by_key = {(s["layer"], s["index"]): s for s in jl["signals"]}
        for s in signals:
            s["jlens"] = by_key.get((s["layer"], s["index"]))
        data["jlens"] = dict(dict_size=jl["dict_size"], target=jl["target_layer"])
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out = run.path("report.html")
    with open(TEMPLATE, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
        g.write(f.read().replace("__DATA__", blob))
    print(f"report: wrote {out} ({len(signals)} signals; {n_pass}/{len(testable)} interpretable)")
