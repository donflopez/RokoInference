import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

draft = Path("/draft")
(draft / "model.safetensors.index.json").write_text('{"weight_map":{}}')
sys.argv.extend(["--speculative-config","--kv-transfer-config","--enable-sleep-mode"])
with patch("os.execvp") as execute:
    runpy.run_path(str(Path(__file__).with_name("draft-start.py")))
    execute.assert_called_once()

from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.candidates import _reachable_store_block_mask
config=NS(blocks_per_chunk=1,alignment_tokens=256,retention_interval=0,dcp_world_size=1)
params=DFlashSlidingWindowManager.Params(sliding_window=2048)
group=NS(manager_cls=DFlashSlidingWindowManager,manager_config=NS(params=params),block_size=64)
for length in range(24576,24833):
    bounds = (length-1,length)
    mask=_reachable_store_block_mask(config,group,0,length//64,None,bounds)
    prior=DFlashSlidingWindowManager.reachable_block_mask(0,length//64,256,64,group.manager_config,retention_interval=0,reachable_boundaries=bounds)
    assert all(new or not old for new,old in zip(mask,prior))
    for b in bounds:
        end=b//256*4
        assert all(mask[end-32:end])
print("PASS 257 DFlash tail alignments, no removed candidates, full valid window for the loader")
