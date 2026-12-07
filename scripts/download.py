"""Download all I-11 pilot models into the shared HF cache (resumable)."""
import sys
from huggingface_hub import snapshot_download

MODELS = [
    "allenai/Llama-3.1-Tulu-3-8B-SFT",
    "allenai/OLMo-2-1124-7B-SFT",
    "allenai/Llama-3.1-Tulu-3-8B-DPO",
    "allenai/OLMo-2-1124-7B-DPO",
    "allenai/Llama-3.1-Tulu-3-8B",
    "unsloth/Qwen2.5-14B-Instruct",
    "unsloth/Llama-3.1-8B-Instruct",
    "microsoft/phi-4",
]
for m in sys.argv[1:] or MODELS:
    print("==", m, flush=True)
    try:
        p = snapshot_download(m, ignore_patterns=["*.pth", "original/*", "*.bin", "*.gguf", "*.onnx"], max_workers=8)
        print("ok", p, flush=True)
    except Exception as e:
        print("FAILED", m, repr(e), flush=True)
print("== ALL DONE", flush=True)
