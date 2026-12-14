"""Run config (defaults + the user's file) and the run folder's bookkeeping."""
import copy
import json
import os

import yaml

DEFAULTS_FILE = os.path.join(os.path.dirname(__file__), "default_config.yaml")

# The settings each stage's output depends on. A stage also depends on every stage before it,
# so changing e.g. the grader invalidates grading and scoring but not the labels.
STAGES = ["signals", "tokenize", "extract", "label", "grade", "score"]
DEPENDS = {
    "signals": ["model.name", "circuits"],
    "tokenize": ["model.name", "corpus"],
    "extract": ["signals", "model", "examples"],
    "label": ["labeler"],
    "grade": ["grader"],
    "score": ["score"],
    "jlens": ["model.name", "jlens"],
}
# jlens is a side branch: it reads the signals and the tokenized corpus, and nothing reads it but the
# report, so its settings never invalidate labels or grades.
CHAIN = {"jlens": ["signals", "tokenize", "jlens"]}


def chain(stage):
    return CHAIN.get(stage) or STAGES[:STAGES.index(stage) + 1]


def later(stage):
    """Stages built on this one's output, so redone after it is."""
    if stage in CHAIN:
        return []
    return STAGES[STAGES.index(stage) + 1:] + [s for s, c in CHAIN.items() if stage in c[:-1]]


def defaults():
    with open(DEFAULTS_FILE) as f:
        return yaml.safe_load(f)


def _merge(base, over, where=""):
    for k, v in over.items():
        if k not in base:
            raise SystemExit(f"config: unknown setting '{where}{k}' (see `acc-interp init` for the full list)")
        if isinstance(base[k], dict) and isinstance(v, dict) and k not in ("vllm", "chat_kwargs", "jobs", "extra"):
            _merge(base[k], v, f"{where}{k}.")
        elif k == "jobs":
            for stage, job in v.items():
                if stage not in base[k]:
                    raise SystemExit(f"config: unknown job '{stage}' (extract, label, grade, score)")
                base[k][stage].update(job)
        else:
            base[k] = v


def _is_file(name):
    return name.endswith((".jsonl", ".json", ".csv", ".parquet", ".txt"))


class Run:
    """A run folder: the config file and every output, plus per-stage status files in .state/."""

    def __init__(self, config_path):
        self.config_path = os.path.abspath(config_path)
        self.dir = os.path.dirname(self.config_path)
        with open(self.config_path) as f:
            user = yaml.safe_load(f) or {}
        self.cfg = defaults()
        _merge(self.cfg, user)
        c = self.cfg
        cc = c["circuits"]
        if cc["graphs"]:
            if c["signals"]:
                raise SystemExit("config: give either 'signals' (a signals file) or 'circuits' (graphs to build it from), not both")
            if not cc["prompts"]:
                raise SystemExit("config: circuits.prompts is required with circuits.graphs (which prompt each graph was traced on)")
            cc["graphs"], cc["prompts"] = self.path(cc["graphs"]), self.path(cc["prompts"])
            c["signals"] = "signals.h5"          # built by the signals stage, in the run folder
        elif not c["signals"]:
            raise SystemExit("config: set 'signals' (an ACC++ signals .h5) or 'circuits' (the graphs to build it from)")
        c["signals"] = self.path(c["signals"])
        if _is_file(c["corpus"]["name"]) or os.path.exists(self.path(c["corpus"]["name"])):
            c["corpus"]["name"] = self.path(c["corpus"]["name"])
        for who in ("labeler", "grader"):
            if c[who]["prompt"]:
                c[who]["prompt"] = self.path(c[who]["prompt"])
        k = c["examples"]["k"]
        if c["labeler"]["n_examples"] is None:
            c["labeler"]["n_examples"] = k
        for who in ("labeler", "grader"):
            if c[who]["n_examples"] > k:
                raise SystemExit(f"config: {who}.n_examples ({c[who]['n_examples']}) > examples.k ({k})")
        if c["grader"]["n_examples"] % c["grader"]["group_size"]:
            raise SystemExit("config: grader.n_examples must be a multiple of grader.group_size")
        for who in ("labeler", "grader"):
            if c[who]["backend"] not in ("vllm", "anthropic", "openai"):
                raise SystemExit(f"config: {who}.backend must be 'vllm', 'anthropic' or 'openai'")
        if c["examples"]["ranking"] not in ("score", "score_attn_uniform"):
            raise SystemExit("config: examples.ranking must be 'score' or 'score_attn_uniform'")
        if c["corpus"]["tokenization"] not in ("concat", "per_doc"):
            raise SystemExit("config: corpus.tokenization must be 'concat' or 'per_doc'")
        j = c["jlens"]
        if isinstance(j["words"], str) or not all(isinstance(w, str) for w in j["words"]):
            raise SystemExit("config: jlens.words must be a list of strings, e.g. [\" Washington\"]")
        if j["lens"]:
            j["lens"] = self.path(j["lens"])
        os.makedirs(os.path.join(self.dir, ".state"), exist_ok=True)

    def path(self, p):
        return p if os.path.isabs(p) else os.path.join(self.dir, p)

    # outputs
    @property
    def tokens(self):
        return self.path("tokens.npy")

    @property
    def tokenizer(self):
        return self.path("tokenizer")

    @property
    def examples(self):
        # top/random examples per layer; labels and grades are added to the same file
        return self.path("examples.h5")

    @property
    def labels_dir(self):
        return self.path("labels")

    # stage status
    def key(self, stage):
        """Every setting the stage's output depends on (its own and all earlier stages')."""
        out = {}
        for s in chain(stage):
            for dotted in DEPENDS[s]:
                if dotted == "circuits" and not self.cfg["circuits"]["graphs"]:
                    continue                     # no graphs: runs keep the settings key they had before
                v = self.cfg
                for part in dotted.split("."):
                    v = v[part]
                out[dotted] = copy.deepcopy(v)
        for who in ("labeler", "grader"):   # how requests are sent doesn't change the results
            if who in out:
                for k in ("key_env", "concurrency"):
                    out[who]["api"].pop(k, None)
        return out

    def _state(self, name):
        return os.path.join(self.dir, ".state", f"{name}.json")

    def status(self, name):
        """None (not started), 'started' or 'done'."""
        p = self._state(name)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)["status"]

    def begin(self, name, stage, force=False):
        """Returns False if this step is already done with the same settings (skip it).
        Refuses to continue a step that was started or finished with different settings."""
        p = self._state(name)
        key = self.key(stage)
        if os.path.exists(p) and not force:
            with open(p) as f:
                st = json.load(f)
            if st["key"] != key:
                changed = sorted(k for k in set(key) | set(st["key"]) if key.get(k) != st["key"].get(k))
                raise SystemExit(
                    f"{name}: settings changed since it ran ({', '.join(changed)}). Use a new run "
                    f"folder, or pass --force to redo {name} (and then every later stage).")
            if st["status"] == "done":
                print(f"{name}: already done, skipping", flush=True)
                return False
            print(f"{name}: resuming", flush=True)
        if force:   # later stages were built on the old output
            for f in os.listdir(os.path.join(self.dir, ".state")):
                if f.split(".")[0].split("_")[0] in later(stage):
                    os.remove(os.path.join(self.dir, ".state", f))
        with open(p, "w") as f:
            json.dump(dict(status="started", key=key), f, indent=1)
        return True

    def done(self, name, **info):
        p = self._state(name)
        with open(p) as f:
            st = json.load(f)
        st.update(status="done", **info)
        with open(p, "w") as f:
            json.dump(st, f, indent=1)

    def require(self, name, what):
        if self.status(name) != "done":
            raise SystemExit(f"{what} needs '{name}' to finish first (acc-interp status {self.config_path})")


def layers_in(h5_path):
    import h5py
    with h5py.File(h5_path, "r") as f:
        return sorted(int(k.split("_")[1]) for k in f if k.startswith("layer_"))
