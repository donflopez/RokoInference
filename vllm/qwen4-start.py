import hashlib
import os
import sys
from pathlib import Path


source = Path("/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/model.py")
if hashlib.sha256(source.read_bytes()).hexdigest() != "6ac67e5a67db527b75806cfa7184327ae22a345d90aeb13d6ec8e21dbdc0f6db":
    raise RuntimeError("Qwen4 module does not match pinned vLLM")
anchor = """            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size, config.hidden_size
            )
"""
extra = """            from vllm.model_executor.offloader import get_offloader
            get_offloader().wrap_modules(iter([self.embed_tokens]), prefix="embed_tokens")
            if not getattr(self.embed_tokens.weight, "_vllm_is_uva_offloaded", False):
                raise RuntimeError("Qwen4 requires mapped token embeddings")
"""
text = source.read_text()
if text.count(anchor) != 1:
    raise RuntimeError("Unexpected Qwen4 input embedding")
updated = text.replace(anchor, anchor + extra)
compile(updated, str(source), "exec")
source.write_text(updated)
if __name__ == "__main__":
    os.execvp("vllm", ["vllm", *sys.argv[1:]])
