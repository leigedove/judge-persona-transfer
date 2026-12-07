"""vLLM backend with the same option_probs interface as common.lm (for models too big for HF on one GPU)."""
import math

import numpy as np

from common.lm import option_token_ids


def safe_util(margin_gb: float = 1.5) -> float:
    """gpu_memory_utilization that passes vLLM's startup free-memory check on a shared GPU.
    (KV size is fixed via kv_cache_memory_bytes, so this value only gates the check.) Uses NVML: no CUDA init."""
    import os
    import pynvml
    pynvml.nvmlInit()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    idx = [int(x) for x in vis.split(",")] if vis else list(range(pynvml.nvmlDeviceGetCount()))
    fr = []
    for i in idx:
        m = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(i))
        fr.append((m.free - margin_gb * 2**30) / m.total)
    return max(0.05, min(0.9, min(fr)))


def load_vllm(model_id: str, tp: int = 1, kv_gb: float = 4.0):
    from vllm import LLM
    llm = LLM(model_id, tensor_parallel_size=tp, max_model_len=4096, kv_cache_memory_bytes=int(kv_gb * 2**30), gpu_memory_utilization=safe_util(), disable_custom_all_reduce=True,
              enable_prefix_caching=True, seed=0)
    return llm.get_tokenizer(), llm


def option_probs_vllm(tok, llm, texts, options, *_):
    """Same contract as common.lm.option_probs; probabilities from top-20 logprobs (mass reported)."""
    from vllm import SamplingParams
    opt_ids = option_token_ids(tok, options)
    prompts = [{"prompt_token_ids": tok.encode(t, add_special_tokens=False)} for t in texts]
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, logprobs=20), use_tqdm=False)
    probs, mass = np.zeros((len(texts), len(options))), np.zeros(len(texts))
    for i, o in enumerate(outs):
        lp = o.outputs[0].logprobs[0]
        po = np.array([sum(math.exp(lp[t].logprob) for t in ids if t in lp) for ids in opt_ids])
        mass[i] = po.sum()
        probs[i] = po / max(po.sum(), 1e-12)
    return probs, mass
