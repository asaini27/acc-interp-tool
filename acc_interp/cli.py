"""acc-interp: English labels for ACC++ signals, and how many of them hold up.

  acc-interp init my_run                      # my_run/config.yaml with every setting
  acc-interp check my_run/config.yaml         # signals file, corpus, disk, GPU
  acc-interp run my_run/config.yaml           # every stage here, in order (resumes)
  acc-interp submit my_run/config.yaml        # or as cluster jobs (SLURM / SGE)
  acc-interp status my_run/config.yaml

One stage at a time: signals, tokenize, extract, jlens, label, grade, score, report
(jlens only with jlens.enabled).
"""
import argparse
import os
import shutil
import subprocess
import sys

from . import config

STAGES = ["signals", "tokenize", "extract", "jlens", "label", "grade", "score", "report"]


def cmd_init(a):
    os.makedirs(a.dir, exist_ok=True)
    path = os.path.join(a.dir, "config.yaml")
    if os.path.exists(path):
        raise SystemExit(f"{path} already exists")
    text = open(config.DEFAULTS_FILE).read()
    if a.signals:
        text = text.replace("signals: null ", f"signals: {os.path.abspath(a.signals)} ", 1)
    with open(path, "w") as f:
        f.write(text)
    print(f"wrote {path}; set 'signals' (a signals file) or 'circuits' (your traced graphs and their prompts), and anything else you want to change, then:\n"
          f"  acc-interp check {path}\n  acc-interp run {path}    (or: acc-interp submit {path})")


def cmd_stage(a):
    run = config.Run(a.config)
    if a.stage == "signals":
        from . import circuits
        circuits.run(run, a.force)
    elif a.stage == "tokenize":
        from . import corpus
        corpus.run(run, a.force)
    elif a.stage == "extract":
        from . import extract
        extract.run(run, a.force)
    elif a.stage == "jlens":
        from . import jlens
        jlens.run(run, a.force)
    elif a.stage == "label":
        from . import label
        label.run(run, a.task, a.ntasks, a.force)
    elif a.stage == "grade":
        from . import grade
        grade.run(run, a.force)
    elif a.stage == "score":
        from . import score
        score.run(run, a.examples)
    elif a.stage == "report":
        from . import report
        report.run(run, a.examples)


def cmd_run(a):
    config.Run(a.config)                             # fail on a bad config before anything starts
    todo = STAGES[STAGES.index(a.start):]
    for s in todo:
        print(f"\n=== {s} ===", flush=True)
        # one process per stage, so each LLM's GPU memory is freed before the next loads
        args = [sys.executable, "-m", "acc_interp", s, a.config] + (["--force"] if a.force and s == a.start else [])
        if subprocess.run(args).returncode:
            raise SystemExit(f"{s} failed; fix it and rerun (finished stages are skipped)")


def cmd_submit(a):
    from . import cluster
    cluster.run(config.Run(a.config), a.dry_run)


def cmd_status(a):
    run = config.Run(a.config)
    stages = ("signals", "tokenize", "extract") if run.cfg["circuits"]["graphs"] else ("tokenize", "extract")
    for s in stages:
        print(f"{s:9s} {run.status(s) or '-'}")
    if run.cfg["jlens"]["enabled"]:
        print(f"jlens     {run.status('jlens') or '-'}")
    if os.path.exists(run.examples):
        layers = config.layers_in(run.examples)
        done = [L for L in layers if run.status(f"label_{L}") == "done"]
        print(f"label     {len(done)}/{len(layers)} layers" + (f" (missing {sorted(set(layers) - set(done))})" if len(done) < len(layers) else ""))
        st = run.status("grade")
        if st == "started":
            import h5py
            with h5py.File(run.examples, "r") as f:
                n = sum(f[k]["topk_indices"].shape[0] for k in f)
                g = sum(int((f[k]["scoring_labels"][:] != 0).any(1).sum()) for k in f if "scoring_labels" in f[k])
            print(f"grade     started, {g}/{n} signals")
        else:
            print(f"grade     {st or '-'}")
    else:
        print("label     -\ngrade     -")
    print(f"score     {'done' if os.path.exists(run.path('summary.json')) else '-'}")
    print(f"report    {'done' if os.path.exists(run.path('report.html')) else '-'}")


def cmd_check(a):
    run = config.Run(a.config)
    c = run.cfg
    ok = True

    def say(good, msg):
        nonlocal ok
        ok &= good
        print(("ok    " if good else "FAIL  ") + msg)

    if c["circuits"]["graphs"]:
        from .circuits import read_prompts
        try:
            items = read_prompts(c["circuits"]["prompts"], c["circuits"]["graphs"])
            say(True, f"circuits: {len(items)} graphs with prompts, from {c['circuits']['prompts']}")
        except (SystemExit, OSError, ValueError, KeyError) as e:
            say(False, f"circuits: {e}")
        try:
            import accpp_tracer
            say(True, f"accpp_tracer {getattr(accpp_tracer, '__version__', '')} installed (builds the signals)")
        except ImportError:
            say(False, "accpp_tracer is not installed (pip install git+https://github.com/gaabrielfranco/accpp-tracer)")
    else:
        from .extract import check_signals
        try:
            layers = check_signals(c["signals"])
            say(True, f"signals: {len(layers)} layers in {c['signals']}")
        except SystemExit as e:
            say(False, str(e))
    j = c["jlens"]
    if j["enabled"]:
        if j["lens"]:
            say(os.path.exists(j["lens"]), f"jlens: lens file {j['lens']}")
        else:
            print(f"      jlens: on; J is fitted on {j['n_docs']} corpus documents of {j['seq_len']} tokens (saved as jlens.pt)")
        if not c["circuits"]["graphs"]:
            print("      jlens: no circuits.prompts, so signals only (no residual or head output on the prompt)")
    name = c["corpus"]["name"]
    if os.path.isabs(name):
        say(os.path.exists(name), f"corpus: local file {name}")
    else:
        print(f"      corpus: Hugging Face dataset {name} (downloaded when tokenize runs)")
    free = shutil.disk_usage(run.dir).free / 1e9
    say(free > 20, f"disk: {free:.0f} GB free in {run.dir} (the run itself needs a few GB; models need more in the HF cache)")
    try:
        import torch
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability()
            print(f"      GPU: {torch.cuda.get_device_name()} (compute capability {cc[0]}.{cc[1]})")
            if c["labeler"]["backend"] == "vllm" and "fp8" in c["labeler"]["model"].lower():
                # only the label stage needs it, often on other GPUs (a cluster job), so a note, not a failure
                print(("ok    " if cc >= (8, 9) else "note  ") + "labeler is FP8: the GPUs that run the label stage "
                      "need compute capability >= 8.9" + ("" if cc >= (8, 9) else " (this one doesn't)"))
        else:
            print("      GPU: none here (fine if the stages run as cluster jobs)")
    except ImportError:
        print("      GPU: torch not installed here")
    for who in ("labeler", "grader"):
        b, api = c[who]["backend"], c[who]["api"]
        if b == "vllm":
            continue
        var = api["key_env"] or {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[b]
        try:
            __import__(b)
            say(True, f"{who}: {b} API, model {c[who]['model']}")
        except ImportError:
            say(False, f"{who}: the {b} package is not installed (pip install {b})")
        if os.environ.get(var):
            print(f"      {who}: {var} is set")
        elif b == "anthropic" and not api["key_env"]:
            print(f"      {who}: {var} not set (fine if you signed in with `ant auth login`)")
        else:
            say(False, f"{who}: {var} is not set")
    try:
        from huggingface_hub import get_token
        print(f"      Hugging Face token: {'found' if get_token() else 'none (needed for gated models such as gemma)'}")
    except Exception:
        pass
    raise SystemExit(0 if ok else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="acc-interp", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="make a run folder with a config file")
    p.add_argument("dir")
    p.add_argument("--signals", help="fill in the signals file")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("run", help="run every stage on this machine")
    p.add_argument("config")
    p.add_argument("--from", dest="start", choices=STAGES, default=STAGES[0], help="start at this stage")
    p.add_argument("--force", action="store_true", help="redo the --from stage even if done")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("submit", help="run every stage as cluster jobs")
    p.add_argument("config")
    p.add_argument("--dry-run", action="store_true", help="write the job scripts without submitting")
    p.set_defaults(fn=cmd_submit)

    for name, fn in (("status", cmd_status), ("check", cmd_check)):
        p = sub.add_parser(name)
        p.add_argument("config")
        p.set_defaults(fn=fn)

    for s in STAGES:
        p = sub.add_parser(s, help=f"run only the {s} stage")
        p.add_argument("config")
        p.add_argument("--force", action="store_true", help="redo even if done / settings changed")
        if s == "label":
            p.add_argument("--task", type=int, default=1, help="this job's number, 1..ntasks")
            p.add_argument("--ntasks", type=int, default=1, help="jobs splitting the layers")
        if s in ("score", "report"):
            p.add_argument("--examples", help="a graded H5 from elsewhere (same signals) instead of this run's")
        p.set_defaults(fn=cmd_stage, stage=s)

    a = ap.parse_args(argv)
    a.fn(a)
