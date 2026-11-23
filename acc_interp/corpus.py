"""Stage 1, tokenize: corpus -> fixed-length token rows (tokens.npy) + the tokenizer that decodes them.

Later stages decode with the saved tokenizer, so every stage sees exactly the tokens extraction
scored, even in an environment without TransformerLens (whose GPT-2 tokenizer differs from
Hugging Face's: it adds <|endoftext|> as <bos>).
"""
import os

import numpy as np


def load_corpus(c):
    from datasets import load_dataset
    name = c["name"]
    if os.path.exists(name):
        ext = os.path.splitext(name)[1].lstrip(".")
        kind = {"jsonl": "json", "txt": "text"}.get(ext, ext)
        ds = load_dataset(kind, data_files=name, split="train")
    else:
        ds = load_dataset(name, split=c["split"])
    if c["column"] not in ds.column_names:
        raise SystemExit(f"corpus: no column '{c['column']}' (columns: {ds.column_names})")
    if c["n_docs"] is not None:
        ds = ds.select(range(min(c["n_docs"], len(ds))))
    return ds


def tokenize_per_doc(corpus, tokenizer, window, column):
    """Each document on its own (no special tokens), joined with <eos>, cut into window-token rows.
    TransformerLens's tokenize_and_concatenate instead joins 1,000 documents into one string, cuts it
    into 20 pieces by character count and tokenizes each, so gemma gets a <bos> at every cut."""
    def tok(batch):
        ids = tokenizer(batch[column], add_special_tokens=False)["input_ids"]
        flat = [t for doc in ids for t in doc + [tokenizer.eos_token_id]]
        n = len(flat) // window
        return {"tokens": np.array(flat[:n * window], dtype=np.int64).reshape(n, window)}
    return corpus.map(tok, batched=True, remove_columns=corpus.column_names)


def run(run, force=False):
    if not run.begin("tokenize", "tokenize", force):
        return
    from transformer_lens import HookedTransformer, utils
    c = run.cfg["corpus"]
    # TransformerLens's tokenizer, the one extraction's model uses
    model = HookedTransformer.from_pretrained(run.cfg["model"]["name"], device=run.cfg["model"]["device"])
    tok = model.tokenizer
    del model
    corpus = load_corpus(c)
    if c["tokenization"] == "per_doc":
        ds = tokenize_per_doc(corpus, tok, c["window"], c["column"])
    else:
        ds = utils.tokenize_and_concatenate(corpus, tok, max_length=c["window"], column_name=c["column"],
                                            add_bos_token=False)
    arr = np.asarray(ds["tokens"], dtype=np.int32)
    np.save(run.tokens, arr)
    tok.save_pretrained(run.tokenizer)
    n_bos = int((arr == tok.bos_token_id).sum()) if tok.bos_token_id is not None else 0
    print(f"tokenize: {len(corpus)} documents -> {arr.shape[0]} rows of {arr.shape[1]} tokens "
          f"({n_bos} <bos> inside rows)", flush=True)
    run.done("tokenize", rows=int(arr.shape[0]), docs=len(corpus))
