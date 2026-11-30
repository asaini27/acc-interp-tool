"""The language models behind the label and grade stages.

Each backend takes a list of conversations (each a list of {"role", "content"} messages, the first
one the system prompt) and returns one reply text per conversation, in order.
  vllm      - a local model on this machine's GPUs (the default)
  anthropic - the Claude API (acc_interp/llm_anthropic.py)
  openai    - any OpenAI-compatible API: OpenAI, or another provider or server (llm_openai.py)
"""
BACKENDS = ("vllm", "anthropic", "openai")


def make(c, stop):
    """c: the labeler or grader section of the config; stop: stop sequences."""
    if c["backend"] == "anthropic":
        from .llm_anthropic import Claude
        return Claude(c, stop)
    if c["backend"] == "openai":
        from .llm_openai import OpenAICompatible
        return OpenAICompatible(c, stop)
    return VLLM(c, stop)


class VLLM:
    def __init__(self, c, stop):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=c["model"], tensor_parallel_size=c["tensor_parallel"], seed=c["seed"], **c["vllm"])
        self.tok = AutoTokenizer.from_pretrained(c["model"])
        self.chat_kwargs = c.get("chat_kwargs") or {}
        self.sampling = SamplingParams(temperature=c["temperature"], max_tokens=c["max_tokens"],
                                       top_p=1.0, stop=stop, seed=c["seed"])

    def generate(self, conversations):
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **self.chat_kwargs)
                   for m in conversations]
        return [out.outputs[0].text for out in self.llm.generate(prompts, self.sampling)]


def run_parallel(fn, items, workers):
    """fn over items with `workers` requests in flight, results in order."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))
