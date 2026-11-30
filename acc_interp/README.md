# acc-interp

English labels for the signals in ACC++ circuits, and a test of how many of those labels hold up.

You give it a signals file from ACC++. For every signal it does four things:

1. Finds the 40 places in a text corpus where the signal fires hardest, plus 40 random places.
2. Has an LLM (the *labeler*) read the top examples and write a one-line label.
3. Has a second LLM (the *judge*) sort a shuffled mix of top and random examples by whether they fit the label.
4. Counts a label as interpretable if the judge picks the top examples significantly more often than the random ones (Fisher exact test, then Benjamini-Hochberg FDR).

## Install

```
pip install -e ".[extract,llm]"    # from the repo root; ".[extract,api]" to label and grade through an API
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

Each stage is skipped if it already finished with the same settings, and picks up where it stopped if it was interrupted. Labeling resumes per layer; grading resumes per signal. If you change a setting after a stage ran, the stage refuses to mix old and new results. Use a new folder, or pass `--force` to redo that stage and everything after it.

## Signals file

One HDF5 group per layer, `layer_<L>`, each with one row per signal:

- `S_U`, `S_V` (`n × d_model`): the destination- and source-side vectors
- `metadata` (`n × ≥2`): column 0 is the prompt ID, column 1 is the attention head
- `edges`, `edge_type` (optional): the circuit edge, shown in the outputs

## Example: our gemma-2-2b run on BU's SCC

[`examples/scc_gemma_pile10k.yaml`](examples/scc_gemma_pile10k.yaml) reproduces our gemma-2-2b pile-10k result: 62.5% of testable signals are interpretable, with the DeepSeek-R1-70B labeler and the Qwen3.8-27B judge.
