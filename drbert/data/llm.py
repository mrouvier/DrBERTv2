"""The LLMs that rewrite documents (drbert.synthesize): vLLM on GPU, or transformers (any device, slower).

Prompts are built with the chat template of the model (Hugging Face tokenizer) and given to the
backend as token ids, so vLLM and transformers see exactly the same tokens (no second BOS token).
"""
from __future__ import annotations

from typing import List, NamedTuple

from ..config import LLMConfig
from ..utils import get_logger

log = get_logger()


class Generation(NamedTuple):
    text: str
    truncated: bool  # stopped by max_new_tokens before the end of the answer
    tokens: int  # generated tokens


class ChatBackend:
    def __init__(self, cfg: LLMConfig):
        from transformers import AutoTokenizer

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        if not getattr(self.tokenizer, "chat_template", None):
            raise ValueError(f"{cfg.model}: the tokenizer has no chat template (an instruct model is needed)")

    def count_tokens(self, texts: List[str]) -> List[int]:
        if not texts:
            return []
        return [len(ids) for ids in self.tokenizer(texts, add_special_tokens=False)["input_ids"]]

    def prompt_ids(self, messages: List[dict]) -> List[int]:
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  **self.cfg.chat_template_kwargs)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def generate(self, prompts: List[List[int]]) -> List[Generation]:
        raise NotImplementedError


class VLLMBackend(ChatBackend):
    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=cfg.model, dtype=cfg.dtype, tensor_parallel_size=cfg.tensor_parallel_size,
                       gpu_memory_utilization=cfg.gpu_memory_utilization, max_model_len=cfg.max_model_len, seed=cfg.seed)
        self.params = SamplingParams(temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k if cfg.top_k > 0 else -1,
                                     max_tokens=cfg.max_new_tokens)

    def generate(self, prompts: List[List[int]]) -> List[Generation]:
        outputs = self.llm.generate([{"prompt_token_ids": ids} for ids in prompts], self.params, use_tqdm=False)
        results = []
        for output in outputs:
            best = output.outputs[0]
            results.append(Generation(best.text, best.finish_reason == "length", len(best.token_ids)))
        return results


class TransformersBackend(ChatBackend):
    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        import torch
        import transformers
        from transformers import AutoModelForCausalLM

        torch.manual_seed(cfg.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
        self.model = AutoModelForCausalLM.from_pretrained(cfg.model, **{dtype_key: getattr(torch, cfg.dtype)})
        self.model.to(self.device).eval()
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else min(self.eos_ids)

    def generate(self, prompts: List[List[int]]) -> List[Generation]:
        import torch

        cfg = self.cfg
        sampling = {"do_sample": True, "temperature": cfg.temperature, "top_p": cfg.top_p, "top_k": cfg.top_k} \
            if cfg.temperature > 0 else {"do_sample": False}
        results: List[Generation] = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # less padding
        for start in range(0, len(order), cfg.batch_size):
            rows = order[start:start + cfg.batch_size]
            width = max(len(prompts[i]) for i in rows)
            input_ids = torch.full((len(rows), width), self.pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
            for row, i in enumerate(rows):  # left padding: the answers start at the same position
                input_ids[row, width - len(prompts[i]):] = torch.tensor(prompts[i])
                attention_mask[row, width - len(prompts[i]):] = 1
            with torch.no_grad():
                output = self.model.generate(input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device),
                                             max_new_tokens=cfg.max_new_tokens, pad_token_id=self.pad_id, **sampling)
            for row, i in enumerate(rows):
                tokens = output[row, width:].tolist()
                end = next((k for k, token in enumerate(tokens) if token in self.eos_ids), None)
                if end is not None:
                    tokens = tokens[:end]
                results[i] = Generation(self.tokenizer.decode(tokens, skip_special_tokens=True), end is None, len(tokens))
        return results


def make_backend(cfg: LLMConfig) -> ChatBackend:
    if not cfg.model:
        raise ValueError("llm.model: give the local directory of the LLM (compute nodes have no internet access)")
    if cfg.backend == "vllm":
        try:
            import vllm  # noqa: F401
        except ImportError:
            raise ImportError("vLLM is not installed in this environment: pip install vllm (ideally in an "
                              "environment of its own, see the README), or llm.backend=transformers") from None
        log.info("Loading %s with vLLM (%d GPU)", cfg.model, cfg.tensor_parallel_size)
        return VLLMBackend(cfg)
    log.info("Loading %s with transformers", cfg.model)
    return TransformersBackend(cfg)
