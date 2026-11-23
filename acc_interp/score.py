"""Stage 5, score: which labels hold up.

Per signal: drop examples where the truth or the judge's answer is -1; the signal is testable
if it has a label and both top and random examples remain. One-sided Fisher exact test on
[[top & yes, top & no], [random & yes, random & no]], then Benjamini-Hochberg over all testable
signals. Interpretable = significant. Headline = interpretable / testable.

Writes signals.csv (one row per signal) and summary.json, and prints the per-layer table.
"""
import ast
import csv
import json

import h5py
import numpy as np


def bh_fdr(pvals, alpha):
    """Benjamini-Hochberg (== statsmodels fdr_bh): boolean mask of significant p-values."""
    p = np.asarray(pvals)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    passed = p[order] <= alpha * (np.arange(1, n + 1) / n)
    sig = np.zeros(n, dtype=bool)
    if passed.any():
        sig[order[:np.max(np.where(passed)) + 1]] = True
    return sig


def judge_stats(h5_path, alpha):
    """{(layer, i): None if not testable, else p, yes_top, yes_rand and pass}."""
    from scipy.stats import fisher_exact
    out = {}
    with h5py.File(h5_path, "r") as f:
        for k in sorted((k for k in f if k.startswith("layer_")), key=lambda k: int(k.split("_")[1])):
            L = int(k.split("_")[1])
            if "scoring_labels_pred" not in f[k]:
                raise SystemExit(f"score: layer {L} is not graded")
            labels, preds = f[k]["scoring_labels"][:], f[k]["scoring_labels_pred"][:]
            for i in range(labels.shape[0]):
                keep = (labels[i] != -1) & (preds[i] != -1)
                yt, yp = labels[i][keep], preds[i][keep]
                if yt.size == 0 or not (np.any(yt == 1) and np.any(yt == 0)):
                    out[(L, i)] = None
                    continue
                a = int(((yt == 1) & (yp == 1)).sum())
                b = int(((yt == 1) & (yp == 0)).sum())
                c = int(((yt == 0) & (yp == 1)).sum())
                d = int(((yt == 0) & (yp == 0)).sum())
                _, p = fisher_exact([[a, b], [c, d]], alternative="greater")
                out[(L, i)] = dict(p=float(p), yes_top=a / (a + b), yes_rand=c / (c + d))
    keys = [k for k, v in out.items() if v is not None]
    for k, s in zip(keys, bh_fdr([out[k]["p"] for k in keys], alpha)):
        out[k]["pass"] = bool(s)
    return out


def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def source_kind(node):
    """ACC++ node string -> 'AH', 'MLP', 'Embedding', 'AH offset', ... ('' if it can't be read)."""
    try:
        comp = ast.literal_eval(node)[1]
    except Exception:
        return ""
    return "AH" if isinstance(comp, int) else str(comp)


def run(run, examples=None):
    """examples: score a graded H5 from elsewhere (same signals file) instead of this run's."""
    if examples is None:
        run.require("grade", "score")
    examples = examples or run.examples
    alpha = run.cfg["score"]["alpha"]
    stats = judge_stats(examples, alpha)

    rows = []
    with h5py.File(examples, "r") as f, h5py.File(run.cfg["signals"], "r") as fs:
        for L in sorted({L for L, _ in stats}):
            g, gs = f[f"layer_{L}"], fs[f"layer_{L}"]
            labels, meta = g["topk_interpretations"][:], gs["metadata"][:]
            edges = gs["edges"][:] if "edges" in gs else None
            etype = gs["edge_type"][:] if "edge_type" in gs else None
            for i in range(len(labels)):
                s = stats[(L, i)]
                rows.append(dict(
                    layer=L, index=i, prompt_id=int(meta[i][0]), head=int(meta[i][1]),
                    source=_s(edges[i][0]) if edges is not None else "",
                    destination=_s(edges[i][1]) if edges is not None else "",
                    source_kind=source_kind(_s(edges[i][0])) if edges is not None else "",
                    side=_s(etype[i]).strip() if etype is not None else "",
                    label=_s(labels[i]),
                    testable=s is not None,
                    interpretable=bool(s and s["pass"]),
                    p_value="" if s is None else s["p"],
                    yes_top="" if s is None else round(s["yes_top"], 4),
                    yes_random="" if s is None else round(s["yes_rand"], 4)))
    with open(run.path("signals.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    per_layer = {}
    for r in rows:
        d = per_layer.setdefault(r["layer"], dict(signals=0, testable=0, interpretable=0))
        d["signals"] += 1
        d["testable"] += r["testable"]
        d["interpretable"] += r["interpretable"]
    tot = {k: sum(d[k] for d in per_layer.values()) for k in ("signals", "testable", "interpretable")}
    frac = tot["interpretable"] / tot["testable"] if tot["testable"] else 0.0
    summary = dict(**tot, fraction=frac, alpha=alpha, per_layer=per_layer)
    with open(run.path("summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"\nsignals:         {tot['signals']}")
    print(f"testable:        {tot['testable']}")
    print(f"interpretable:   {tot['interpretable']}  (FDR < {alpha})")
    print(f"FRACTION:        {100 * frac:.1f}% of testable signals\n")
    print("per layer (interpretable / testable):")
    for L, d in per_layer.items():
        p = 100 * d["interpretable"] / d["testable"] if d["testable"] else 0.0
        print(f"  layer {L:2d}: {d['interpretable']:5d} / {d['testable']:5d}  ({p:5.1f}%)")
    print(f"\nwrote {run.path('signals.csv')} and {run.path('summary.json')}")
