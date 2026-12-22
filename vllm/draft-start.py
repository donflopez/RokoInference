import ast
import hashlib
import json
import os
import sys
from pathlib import Path

source = Path("/usr/local/lib/python3.14/dist-packages/vllm/model_executor/models/qwen3_dflash.py")
if "--speculative-config" in sys.argv:
    if hashlib.sha256(source.read_bytes()).hexdigest() != "8cff4123ac382a50f901439aaf8bfd3235e6cfa67976342a1ea573cf4cf2c49b":
        raise RuntimeError("DFlash module does not match pinned vLLM")
    draft = Path("/draft")
    weights = json.loads((draft / "model.safetensors.index.json").read_bytes())["weight_map"]
    if any("embed_tokens" in k or "lm_head" in k for k in weights):
        raise RuntimeError("Expected a draft that shares both vocabulary tables")
    text = source.read_text()
    lines = text.splitlines(keepends=True)
    nodes = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Assign)
             and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
             and ast.unparse(n.targets[0]) in ("self.lm_head", "self.embed_tokens")
             and n.value.func.id in ("ParallelLMHead", "VocabParallelEmbedding")]
    if len(nodes) != 2:
        raise RuntimeError("Unexpected DFlash initialization")
    for node in sorted(nodes, key=lambda n: -n.lineno):
        start = node.lineno - 1
        body = lines[start:node.end_lineno]
        lines[start:node.end_lineno] = ['        with torch.device("meta"):\n'] + ["    " + line for line in body]
    updated = "".join(lines)
    compile(updated, str(source), "exec")
    source.write_text(updated)
    if "--kv-transfer-config" in sys.argv:
        candidates = source.parents[2] / "distributed/kv_transfer/kv_connector/v1/offloading/store_triggers/candidates.py"
        if hashlib.sha256(candidates.read_bytes()).hexdigest() != "6ce9bfb27bb218a8d45d477355075f597d4dc348e7ed6392f19acafdf9d58243":
            raise RuntimeError("Offload candidate selector does not match pinned vLLM")
        before = "    return group_config.manager_cls.reachable_block_mask("
        after = """    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
    manager = group_config.manager_cls
    if manager is DFlashSlidingWindowManager:
        manager = SlidingWindowManager
    return manager.reachable_block_mask("""
        text = candidates.read_text()
        if text.count(before) != 1:
            raise RuntimeError("Unexpected offload store mask")
        updated = text.replace(before, after)
        compile(updated, str(candidates), "exec")
        candidates.write_text(updated)
if "--enable-sleep-mode" in sys.argv:
    marlin = source.parents[1] / "layers/quantization/utils/marlin_utils_fp4.py"
    if hashlib.sha256(marlin.read_bytes()).hexdigest() != "ea5b60f29652c369081cacf4844d0dc4a70e4ddd73f67611e557655cd5f6a9d4":
        raise RuntimeError("Marlin module does not match pinned vLLM")
    text = marlin.read_text()
    start = text.index("    ws_float = marlin_scales.float()")
    end = text.index("        if max_val <", start)
    replacement = """    max_val = marlin_scales.amax().float() * (2**7)
    if max_val.isnan():
        max_val = marlin_scales.masked_fill(~(marlin_scales > 0), 0).amax().float() * (2**7)
    if max_val > 0:
"""
    text = text[:start] + replacement + text[end:]
    text = text.replace('replace_parameter(layer, "weight", marlin_qweight)\n', 'replace_parameter(layer, "weight", marlin_qweight)\n    del qweight\n')
    compile(text, str(marlin), "exec")
    marlin.write_text(text)
    if "--speculative-config" in sys.argv:
        runner = source.parents[2] / "v1/worker/gpu/model_runner.py"
        if hashlib.sha256(runner.read_bytes()).hexdigest() != "7df575b34c84e86cf881bcd330102940dc697ccd7e9b485861f1ae2fa13b8bc9":
            raise RuntimeError("Model runner does not match pinned vLLM")
        text = runner.read_text()
        before = "with self.jit_warmup_registry.activate():\n                self.model = model or model_loader.load_model("
        after = "from vllm.device_allocator import get_mem_allocator_instance\n            with get_mem_allocator_instance().use_memory_pool(tag='weights'), self.jit_warmup_registry.activate():\n                self.model = model or model_loader.load_model("
        if text.count(before) != 1:
            raise RuntimeError("Unexpected weights scope")
        text = text.replace(before, after)
        compile(text, str(runner), "exec")
        runner.write_text(text)
os.execvp("vllm", ["vllm", *sys.argv[1:]])
