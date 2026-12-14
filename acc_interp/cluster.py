"""submit: write one job script per stage into <run>/jobs/ and a submit.sh that queues them in
order, each waiting for the one before. Works for SLURM and SGE; everything site-specific
(GPUs, time limits, modules, conda environments) comes from the cluster section of the config."""
import os
import re
import subprocess

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STEPS = [   # job, the commands it runs
    ("extract", ["signals", "tokenize", "extract", "jlens"]),
    ("label", ["label"]),
    ("grade", ["grade"]),
    ("score", ["score", "report"]),
]


def write_jobs(run):
    cl = run.cfg["cluster"]
    sched = cl["scheduler"]
    if sched not in ("slurm", "sge"):
        raise SystemExit("cluster.scheduler must be 'slurm' or 'sge'")
    jobs_dir = run.path("jobs")
    logs = run.path("logs")
    os.makedirs(jobs_dir, exist_ok=True)
    os.makedirs(logs, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9_]", "_", os.path.basename(run.dir))[:20]
    d = "#SBATCH" if sched == "slurm" else "#$"

    paths = []
    for job, cmds in STEPS:
        j = cl["jobs"][job]
        name = f"ai_{tag}_{job}"
        tasks = int(j.get("tasks", 1)) if job == "label" else 1
        task_var = "SLURM_ARRAY_TASK_ID" if sched == "slurm" else "SGE_TASK_ID"
        log = os.path.join(logs, f"{job}" + (".%a" if sched == "slurm" else ".$TASK_ID") * (tasks > 1) + ".log")
        if sched == "slurm":
            head = [f"{d} --job-name={name}", f"{d} --output={log}"]
            if tasks > 1:
                head.append(f"{d} --array=1-{tasks}")
        else:
            head = [f"{d} -N {name}", f"{d} -j y", f"{d} -o {log}"]
            if tasks > 1:
                head.append(f"{d} -t 1-{tasks}")
        head += [f"{d} {o}" for o in list(cl["options"]) + list(j.get("options", []))]
        body = ["set -e"] + list(cl["setup"]) + list(j.get("setup", [])) + [
            f"export PYTHONPATH={PKG_PARENT}:$PYTHONPATH", f"cd {run.dir}"]
        for c in cmds:
            extra = f" --task ${task_var} --ntasks {tasks}" if c == "label" and tasks > 1 else ""
            body.append(f"python -m acc_interp {c} {run.config_path}{extra}")
        path = os.path.join(jobs_dir, f"{job}.sh")
        with open(path, "w") as f:
            f.write("#!/bin/bash -l\n" + "\n".join(head) + "\n\n" + "\n".join(body) + "\n")
        paths.append((job, name, path))

    sub = ["#!/bin/bash", "set -e"]
    prev = None
    for job, name, path in paths:
        if sched == "slurm":
            dep = f" --dependency=afterok:${prev}" if prev else ""
            sub.append(f"{job}=$(sbatch --parsable{dep} {path})")
            prev = job
        else:
            dep = f" -hold_jid {prev}" if prev else ""
            sub.append(f"qsub{dep} {path}")
            prev = name
    sub.append(f'echo "queued {len(paths)} jobs; logs in {logs}"')
    submit = os.path.join(jobs_dir, "submit.sh")
    with open(submit, "w") as f:
        f.write("\n".join(sub) + "\n")
    return submit


def run(run, dry_run=False):
    submit = write_jobs(run)
    print(f"wrote job scripts to {os.path.dirname(submit)}")
    if dry_run:
        print(f"submit them with: bash {submit}")
        return
    subprocess.run(["bash", submit], check=True)
