# acc-interp

English labels for the signals in ACC++ circuits, and a test of how many of those labels hold up.

You give it the circuits you traced with ACC++: the graph files and the prompts they were traced on (or a signals file built from them). For every signal it does four things:

1. Finds the 40 places in a text corpus where the signal fires hardest, plus 40 random places.
2. Has an LLM (the *labeler*) read the top examples and write a one-line label.
3. Has a second LLM (the *judge*) sort a shuffled mix of top and random examples by whether they fit the label.
4. Counts a label as interpretable if the judge picks the top examples significantly more often than the random ones (Fisher exact test, then Benjamini-Hochberg FDR).

## Install

```
git clone https://github.com/asaini27/acc-interp-tool.git
pip install -e "acc-interp-tool[extract,llm]"    # "[extract,api]" to label and grade through an API
```

The labeling and grading models run on [vLLM](https://docs.vllm.ai), and each needs one or two large GPUs. Rotary models such as gemma also need `accpp_tracer` from the ACC++ repo. Each stage can run in its own environment, because stages share only files. If you can't install into an environment, `python -m acc_interp` works with the repo on `PYTHONPATH`.

## Use

```
acc-interp init my_run --signals path/to/signals.h5   # my_run/config.yaml, every setting listed
acc-interp check my_run/config.yaml                   # signals file, corpus, disk, GPU
acc-interp run my_run/config.yaml                     # all stages on this machine
acc-interp submit my_run/config.yaml                  # or as SLURM / SGE jobs
acc-interp status my_run/config.yaml
```

Everything a run produces goes into its folder:

| File | What it is |
|---|---|
| `tokens.npy`, `tokenizer/` | the corpus as token rows, and the tokenizer that decodes them |
| `examples.h5` | per layer: top and random examples, labels, and the judge's answers |
| `labels/` | labels per layer, before they're merged into `examples.h5` |
| `signals.csv` | one row per signal: edge, label, testable, interpretable, p-value |
| `summary.json` | totals and the per-layer table |
| `report.html` | a page to browse a sample of signals and their examples |

## Stages

| Stage | Settings in `config.yaml` |
|---|---|
| `tokenize` | `corpus`: dataset or local file, column, number of docs, `window`, `tokenization` |
| `extract` | `examples`: `k`, `ranking` (`score` or `score_attn_uniform`), batch sizes, seed |
| `label` | `labeler`: model, GPUs, examples shown, temperature, prompt file, vLLM options |
| `grade` | `grader`: model, GPUs, examples graded, group size, chat-template options, prompt file |
| `score` | `score.alpha` |
| `report` | how many signals to show |

Each stage is skipped if it already finished with the same settings, and picks up where it stopped if it was interrupted. Labeling resumes per layer; grading resumes per signal. If you change a setting after a stage ran, the stage refuses to mix old and new results. Use a new folder, or pass `--force` to redo that stage and everything after it.

## Labeling and grading through an API

The labeler and the judge don't have to run on your own GPUs. Set `backend` to `anthropic` (the Claude API) or `openai` (OpenAI, or any provider or server with an OpenAI-compatible API), install the extra with `pip install -e ".[api]"`, and set the API key:

```yaml
labeler:
  backend: anthropic
  model: claude-opus-5-5
grader:
  backend: anthropic
  model: claude-opus-5-5
  api: {effort: low}
```

```
export ANTHROPIC_API_KEY=...      # or OPENAI_API_KEY; or name your own variable in api.key_env
```

Tokenizing and extracting still run the traced model on the corpus (GPT-2 is fine on a laptop CPU; gemma is faster with a GPU), but labeling and grading then need no GPU at all. Costs scale with the number of signals: each one takes one labeling request and `n_examples / group_size` grading requests. Results depend on which models label and grade, so report them with your numbers (the config in the run folder records them).

The `openai` backend isn't limited to OpenAI: it works with any service that offers an OpenAI-compatible chat API. Set `api.base_url` to the provider's endpoint and `api.key_env` to the variable holding its key. For example (check each provider's docs for the current URL):

| Provider | `api.base_url` |
|---|---|
| OpenAI | leave it `null` |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| Mistral | `https://api.mistral.ai/v1` |
| DeepSeek | `https://api.deepseek.com` |
| Together | `https://api.together.xyz/v1` |
| Groq | `https://api.groq.com/openai/v1` |
| OpenRouter (many models behind one key) | `https://openrouter.ai/api/v1` |
| Ollama on your own machine | `http://localhost:11434/v1` |
| a vLLM server | `http://<host>:8000/v1` |

For a reasoning model whose answer comes with its thinking in `<think>...</think>`, keep `labeler.reasoning: true`; otherwise set it to `false`.

## Starting from circuit graphs

ACC++ saves each traced circuit as a graph (`nx.write_graphml`, or a pickled networkx graph). Each edge holds only one side of its signal, and the graph doesn't record its prompt, so the first stage, `signals`, rebuilds both sides of every edge from the model and writes `signals.h5` into the run folder. It needs `accpp_tracer` (`pip install git+https://github.com/gaabrielfranco/accpp-tracer`) and two things in the config:

```yaml
model:
  name: gpt2-small                  # the model you traced
circuits:
  graphs: my_graphs/                # the .graphml / .pkl files
  prompts: my_graphs/prompts.jsonl  # which prompt each graph was traced on
```

with one line per graph in `prompts.jsonl`:

```
{"graph": "circuit_0.graphml", "prompt": "When Mary and John went to the store, John gave a drink to"}
{"graph": "circuit_1.graphml", "prompt": "After Sarah and Tom met at the park, Tom handed a book to", "prompt_id": 7}
```

Use the exact prompt string you passed to `Tracer.trace`, and the same `prepend_bos` (`circuits.prepend_bos`; leave it `null` if you used the default). Instead of `"prompt"` you can give the token ids, `"tokens": [...]`. `prompt_id` is optional (default: the line number) and appears in the results so you can match signals back to prompts.

## Signals file

If you already have one (for example, built by the ACC++ repo's `extract_signals.py`), set `signals:` instead of `circuits:`. One HDF5 group per layer, `layer_<L>`, each with one row per signal:

- `S_U`, `S_V` (`n × d_model`): the destination- and source-side vectors
- `metadata` (`n × ≥2`): column 0 is the prompt ID, column 1 is the attention head
- `edges`, `edge_type` (optional): the circuit edge, shown in the outputs

## Example: our gemma-2-2b run on BU's SCC

[`examples/scc_gemma_pile10k.yaml`](acc_interp/examples/scc_gemma_pile10k.yaml) reproduces our gemma-2-2b pile-10k result: 62.5% of testable signals are interpretable, with the DeepSeek-R1-70B labeler and the Qwen3.8-27B judge.
