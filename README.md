# acc-interp

**Turn the circuits you traced with ACC++ into English labels, and find out which labels hold up.**

ACC++ gives you a circuit: a graph of the attention heads and MLPs a model used for one prompt. Each edge carries a *signal*, a direction in the model's internal space. acc-interp tells you what each of those signals means:

```
your ACC++ graphs  ──►  find where each signal fires in ordinary text  ──►  an LLM writes a label
                                                                                   │
        report.html  ◄──  statistical test  ◄──  a second LLM checks the label  ◄──┘
```

For every signal you get a one-line label, for example *"the definite article 'the' before a place name"*, and a verdict: **interpretable** or not. Optionally, the [J-lens](#read-signals-as-words-with-the-j-lens) also reads each signal directly as a ranked list of words, with no LLM.

---

## What you need

- **Python 3.10 or newer**, required by ACC++.
- **Your ACC++ circuits**: the graph files you saved, and the exact prompt each one was traced on.
- **One way to run the labeling models.** Choose one:
  - **An API key** for Claude, OpenAI, or any OpenAI-compatible provider. No GPU needed. This is the easiest option.
  - **Large GPUs** to run open models locally with vLLM. The defaults need 2 GPUs for the labeler and 2 for the judge.
- **A GPU for the traced model** helps for anything bigger than GPT-2. GPT-2 runs fine on a laptop CPU.
- **A Hugging Face token** if your model is gated, such as gemma: run `huggingface-cli login` once.

---

## Step by step

### 1. Install

```bash
git clone https://github.com/asaini27/acc-interp-tool.git
pip install -e "acc-interp-tool[extract,api]"     # label and grade through an API
#   or  "acc-interp-tool[extract,llm]"             # label and grade on your own GPUs (vLLM)
pip install git+https://github.com/gaabrielfranco/accpp-tracer
```

Or, without cloning: `pip install "acc-interp[extract,api] @ git+https://github.com/asaini27/acc-interp-tool"`. Clone it if you want to change the code or run the tests.

`extract` installs what runs your model over text (and the J-lens). `api` or `llm` installs what runs the labeling models. ACC++ itself is needed to read your circuits.

### 2. Save your circuits, and which prompt each came from

When you trace, save each graph and note its prompt. A graph file **does not store its prompt**, and acc-interp needs the prompt to rerun the model on it.

```python
import json
import networkx as nx

prompt = "When Mary and John went to the store, John gave a drink to"
G = tracer.trace(prompt, answer_token=" Mary")
nx.write_graphml(G, "my_graphs/ioi.graphml")        # graphml can't hold arrays: if you traced with
                                                    # signals=..., remove each edge's "signal" first

with open("my_graphs/prompts.jsonl", "a") as f:     # one line per graph
    f.write(json.dumps({"graph": "ioi.graphml", "prompt": prompt}) + "\n")
```

`my_graphs/prompts.jsonl` then looks like this:

```
{"graph": "ioi.graphml", "prompt": "When Mary and John went to the store, John gave a drink to"}
{"graph": "seattle.graphml", "prompt": "The capital of the state containing Seattle is"}
```

The prompt must be **exactly** the one you passed to `tracer.trace`.

### 3. Make a run folder

```bash
acc-interp init my_run
```

This creates `my_run/config.yaml`, which lists every setting with its default and a comment. Everything the run produces will go into `my_run/`.

### 4. Edit the config

Open `my_run/config.yaml` and change only what you need. Lines you don't touch keep their defaults. A typical setup:

```yaml
circuits:
  graphs: ../my_graphs                     # folder with your graph files
  prompts: ../my_graphs/prompts.jsonl      # the file from step 2

model:
  name: gpt2-small                         # the model you traced (TransformerLens name)
  device: cpu                              # or cuda

corpus:
  name: NeelNanda/pile-10k                 # the text to search for examples (any HF dataset or local file)

labeler:                                   # the LLM that writes the labels
  backend: anthropic
  model: claude-opus-5-5
grader:                                    # the LLM that checks them
  backend: anthropic
  model: claude-opus-5-5
```

Relative paths are relative to the run folder. For an API backend, also set your key:

```bash
export ANTHROPIC_API_KEY=...               # or OPENAI_API_KEY for the openai backend
```

### 5. Check before you start

```bash
acc-interp check my_run/config.yaml
```

This catches setup problems in seconds instead of hours into a run: a graph file that isn't there, ACC++ not installed, a missing API key, a GPU too old for the model. Each line says `ok` or `FAIL`.

### 6. Run it

**On your own machine:**

```bash
acc-interp run my_run/config.yaml
```

**On a cluster (SLURM or SGE):** fill in the `cluster:` section of the config (see [Running on a cluster](#running-on-a-cluster)), then:

```bash
acc-interp submit my_run/config.yaml --dry-run     # writes the job scripts so you can look at them
acc-interp submit my_run/config.yaml               # queues them, each waiting for the one before
```

The run goes through these stages, in order:

| Stage | What it does |
|---|---|
| `signals` | reads your graphs and rebuilds both sides of every edge's signal → `signals.h5` |
| `tokenize` | cuts the text corpus into rows of 32 tokens |
| `extract` | runs your model over the corpus and keeps, per signal, the 40 places it fires hardest and 40 random places |
| `jlens` | only with `jlens.enabled: true`: reads every signal as words with the J-lens ([below](#read-signals-as-words-with-the-j-lens)) |
| `label` | the labeler reads the top examples and writes one label |
| `grade` | the judge sees top and random examples mixed together and marks which ones fit the label |
| `score` | a statistical test: does the label pick out the top examples better than chance? |
| `report` | builds the HTML page |

### 7. Watch progress

```bash
acc-interp status my_run/config.yaml
```

This shows which stages are done, and how far labeling and grading have got. **If something stops** (a crash, a job hitting its time limit), run the same command again. Finished stages are skipped, and labeling and grading continue where they stopped.

### 8. Read the results

Everything is in `my_run/`:

| File | Open it to |
|---|---|
| `report.html` | **start here.** Browse signals: the label, the verdict, and the examples behind it (open in a browser) |
| `summary.json` | get the headline number, for example "16 of 23 testable signals interpretable (70%)", and a per-layer table |
| `signals.csv` | get one row per signal (edge, label, interpretable or not, p-value) for your own analysis |
| `jlens.csv`, `jlens.json` | with the J-lens on: each signal's top words and the ranks of your words (the report shows them too) |

How to read a signal's verdict:

- **Interpretable:** the judge said "fits the label" much more often for the signal's top examples than for random ones. The label describes what the signal does.
- **Not interpretable:** the judge couldn't tell top from random examples using the label.
- **Not testable:** the labeler gave no label, or the judge's answers couldn't be read.

---

## Common tasks

**Try a different setting (another judge, more examples, ...).** Use a new run folder, so you keep both results. If you change a setting in a folder that has already run, the tool stops rather than mixing old and new results:

```
grade: settings changed since it ran (grader). Use a new run folder, or pass --force to redo grade (and then every later stage).
```

`acc-interp run my_run/config.yaml --force` redoes the run from the first stage. Add `--from grade` to start at a later stage.

**Run a single stage.** Every stage has its own command:

```bash
acc-interp grade my_run/config.yaml
```

**Label your circuits with a different provider.** The `openai` backend works with any OpenAI-compatible API. Set `api.base_url` to the provider's address and `api.key_env` to the name of the variable holding your key:

```yaml
labeler:
  backend: openai
  model: gemini-2.5-pro
  api: {base_url: "https://generativelanguage.googleapis.com/v1beta/openai/", key_env: GEMINI_API_KEY}
```

| Provider | `api.base_url` |
|---|---|
| OpenAI | leave it `null` |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| Mistral | `https://api.mistral.ai/v1` |
| DeepSeek | `https://api.deepseek.com` |
| Together | `https://api.together.xyz/v1` |
| Groq | `https://api.groq.com/openai/v1` |
| OpenRouter (many models, one key) | `https://openrouter.ai/api/v1` |
| Ollama on your machine | `http://localhost:11434/v1` |
| your own vLLM server | `http://<host>:8000/v1` |

Check each provider's docs for the current URL. If the labeler is a reasoning model that writes `<think>...</think>` before its answer, keep `labeler.reasoning: true`; otherwise set it to `false`.

**Cost of an API run.** Each signal takes 1 labeling request and 4 judging requests (20 top + 20 random examples, judged 5 + 5 at a time). A 25-signal circuit is about 125 requests.

### Read signals as words with the J-lens

The labels above describe where a signal fires in ordinary text. The J-lens answers a different question: **which words does this signal point to?** It runs the signal through the model's own output layer (the step that turns its last vector into a score for every word), after translating it from its layer to a late layer with **J**, the average Jacobian of the residual stream. No LLM is involved. Turn it on in the config:

```yaml
jlens:
  enabled: true
  words: [" Washington", " Olympia"]    # optional: report these words' ranks (single tokens, usually with a leading space)
```

What it does:

1. **Fits J once** on the first 25 corpus documents (128 tokens each) and saves it as `jlens.pt`. For gemma-2-2b this takes a few minutes on one GPU. It is reused on reruns while those settings stay the same, and `jlens.lens: other_run/jlens.pt` reuses one from another run of the same model.
2. **Reads every signal**, both sides (S_U and S_V) and both signs, since a signal's sign is arbitrary. Words are ranked among the 1,000 most common corpus tokens plus your `words` (`jlens.dict_size`; `0` means the whole vocabulary), so rare junk tokens can't win. Rank 1 is the word the signal points to most.
3. **On the traced prompt** (when you gave `circuits`): reads the residual stream at the signal's destination and source tokens, and what the downstream head writes when it attends to the source (its OV output).

Each reading is made at the downstream head's layer, where the head reads the signal, and at the upstream node's layer; the report has a button for each. Layers at or past the target (the second-to-last layer) are read directly, which is the plain logit lens. The ranks come with no significance test.

The J-lens follows the recipe of the released lenses at [camilablank/workspace-lenses](https://huggingface.co/camilablank/workspace-lenses).

**Report your numbers with the models you used.** Results depend on the labeler and the judge. The `config.yaml` in the run folder records both.

---

## Running on a cluster

`acc-interp submit` writes four jobs and queues them in order:

| Job | Runs | Needs |
|---|---|---|
| extract | signals, tokenize, extract, jlens | 1 GPU |
| label | label | the labeler's GPUs (none with an API) |
| grade | grade | the judge's GPUs (none with an API) |
| score | score, report | CPU only |

Everything site-specific goes in the `cluster:` section of the config: options passed to the scheduler as they are, and setup lines run at the start of each job. A SLURM example:

```yaml
cluster:
  scheduler: slurm                        # or sge
  options: ["--account=my_lab"]           # for every job
  setup:
    - source ~/miniconda3/bin/activate acc
  jobs:
    extract: {options: ["--gres=gpu:1", "--time=6:00:00"]}
    label:   {options: ["--gres=gpu:2", "--time=12:00:00"], tasks: 4}   # 4 jobs label layers in parallel
    grade:   {options: ["--gres=gpu:2", "--time=12:00:00"]}
    score:   {options: ["--time=1:00:00"]}
```

**GPU size for the extract job.** For gemma-2-2b it needs a GPU with more than 16 GB of memory: the `signals` stage (ACC++ rebuilding each edge's signal) runs out of memory on 16 GB cards such as the V100-16GB. A 48 GB card (L40S, A6000) or an 80 GB one (A100, H100) works. GPT-2 runs on anything, or on the CPU.

Job scripts go in `my_run/jobs/` and their logs in `my_run/logs/`. For a full working example on an SGE cluster, see [`acc_interp/examples/scc_gemma_pile10k.yaml`](acc_interp/examples/scc_gemma_pile10k.yaml).

---

## The settings you're most likely to change

Run `acc-interp init` to see all of them, each with a comment.

| Setting | Default | What it controls |
|---|---|---|
| `model.name` | `gemma-2-2b` | the model you traced |
| `model.device` | `cuda` | `cpu` if you have no GPU |
| `corpus.name` | `NeelNanda/pile-10k` | where examples come from: a Hugging Face dataset, or a local `.jsonl` / `.txt` / `.csv` / `.parquet` |
| `corpus.n_docs` | all | use only the first N documents (quicker trial runs) |
| `corpus.tokenization` | `concat` | `per_doc` keeps each document separate, so a beginning-of-text token never lands mid-sentence |
| `examples.k` | `40` | top (and random) examples kept per signal |
| `labeler.backend` / `.model` | vLLM, DeepSeek-R1-Distill-Llama-70B | who writes the labels |
| `grader.backend` / `.model` | vLLM, Qwen3.8-27B | who checks them |
| `grader.n_examples` | `20` | top and random examples the judge sees per signal |
| `score.alpha` | `0.05` | false discovery rate for calling a signal interpretable |
| `jlens.enabled` / `.words` | off, none | read every signal with the J-lens; words whose rank to report |
| `circuits.prepend_bos` | model default | set it if you passed `prepend_bos` to `tracer.trace` |

---

## If something goes wrong

| You see | What it means, and what to do |
|---|---|
| `node token ' John (1)' is not in the prompt's tokens` | The prompt in `prompts.jsonl` isn't the one the graph was traced on, or `prepend_bos` differs. Copy the exact string you traced with. |
| `settings changed since it ran (...)` | You edited the config after a stage ran. Use a new run folder, or add `--force`. |
| `unknown setting 'model.nmae'` | A typo in the config. The message names the setting. |
| `note  labeler is FP8: ... need compute capability >= 8.9` | The default labeler needs a newer GPU (L40S, H100) for the label stage. Ask your cluster for one, or use an API backend. If this run doesn't label (for example only the J-lens), ignore it. |
| `CUDA error: no kernel image is available for execution on the device` | The GPU is older than your PyTorch supports (for example a P100). Ask for a newer one; on SGE clusters such as BU's SCC, `-l gpu_c=7.0` or higher. |
| `CUDA out of memory` in the `signals` stage | Rebuilding signals with ACC++ needs more than 16 GB of GPU memory for gemma-2-2b. Ask for a larger GPU; on the SCC, `-l gpu_c=8.9` gets 48 GB L40S cards. |
| `acc-interp: command not found` | The command was installed somewhere not on your `PATH`. Use `python -m acc_interp` instead; it does the same thing. |
| gemma fails to download | It's gated: accept its license on Hugging Face and run `huggingface-cli login`. |
| a job died partway | Run the same command again. It continues where it stopped. |
| `jlens: word ' Washington state' is 2 tokens` | `jlens.words` takes single tokens. Most words need a leading space: `" Washington"`. |
| out of GPU memory while fitting J | Lower `jlens.batch` (output dimensions per backward pass). |

---

## Already have a signals file?

If you built one yourself, for example with the ACC++ repo's `extract_signals.py`, set `signals: path/to/signals.h5` in the config **instead of** `circuits:`, and the `signals` stage is skipped. Expected format: one HDF5 group per layer, `layer_<L>`, each holding one row per signal:

- `S_U`, `S_V` (`n × d_model`): the destination-side and source-side vectors
- `metadata` (`n × ≥2`): column 0 is the prompt ID, column 1 is the attention head
- `edges`, `edge_type` (optional): the circuit edge, shown in the outputs

---

## How the test works

For each signal:

1. **Examples.** Every pair of tokens in the corpus gets a score, (destination token · S_U) × (source token · S_V), using the model's internal state where the head reads it. Pairs the head barely attends to are skipped. The 40 highest-scoring pairs are the *top examples*; 40 pairs drawn at random are the *random examples*.
2. **Label.** The labeler sees the top examples, each with the destination token marked `<< >>` and the source token marked `[[ ]]`, and writes one label (or says none fits).
3. **Judge.** The judge gets the label and 20 top + 20 random examples, shuffled, 5 + 5 per request. For each example it answers whether the marked tokens fit the label.
4. **Score.** A one-sided Fisher exact test asks whether the judge said "fits" more often for top examples than random ones. A Benjamini-Hochberg correction across all signals keeps the false discovery rate at `score.alpha`. Signals that pass are *interpretable*; the headline number is interpretable ÷ testable.

---

## For developers: tests

```bash
pip install -e ".[extract,test]"
pip install git+https://github.com/gaabrielfranco/accpp-tracer
pytest
```

The tests take about a minute and a half on a laptop CPU. They run every stage, the J-lens included, on a real ACC++ circuit, the IOI prompt traced on GPT-2 small (`tests/data/`, rebuilt by `tests/data/make_circuit.py`), with a small text corpus and a stand-in for the labeling LLMs.
