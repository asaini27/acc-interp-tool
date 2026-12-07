"""
Make the test circuit: trace one IOI prompt on GPT-2 small with ACC++ and save it the way a user
would hand it to acc-interp, as a graph file plus prompts.jsonl. CPU only, about a minute.

  pip install git+https://github.com/gaabrielfranco/accpp-tracer
  python tests/data/make_circuit.py        # -> tests/data/circuit_gpt2/
"""
import json
import os
import time

import networkx as nx
import torch
from transformer_lens import HookedTransformer

import accpp_tracer
from accpp_tracer import Tracer

PROMPT = "When Mary and John went to the store, John gave a drink to"
ANSWER, WRONG = " Mary", " John"          # IOI: traced on the logit difference Mary - John (seeding="linear")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "circuit_gpt2")


def main():
    torch.set_grad_enabled(False)
    model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
    t0 = time.time()
    G = Tracer(model, device="cpu").trace(PROMPT, answer_token=ANSWER, wrong_token=WRONG, seeding="linear")
    for _, _, d in G.edges(data=True):        # graphml holds only plain values
        d.pop("signal", None)
        for k in list(d):
            if not isinstance(d[k], (str, int, float, bool)):
                d[k] = str(d[k])
    os.makedirs(OUT, exist_ok=True)
    nx.write_graphml(G, os.path.join(OUT, "ioi.graphml"))
    with open(os.path.join(OUT, "prompts.jsonl"), "w") as f:
        f.write(json.dumps({"graph": "ioi.graphml", "prompt": PROMPT, "answer": ANSWER, "wrong": WRONG, "seeding": "linear"}) + "\n")
    n_sig = sum("svs_used" in d for _, _, d in G.edges(data=True))
    print(f"accpp_tracer {getattr(accpp_tracer, '__version__', '?')}: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} edges, {n_sig} with signals, {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
