import os, time, threading, tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from vllm.v1.kv_offload.base import LookupResult, make_offload_key
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.base import ParentContext
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from roko_kv import BlockBudget

block = 4096
data = memoryview(bytearray(block * 5)).cast("B", shape=(5, block))
primary = ParentContext(threading.Lock(), data)
req = NS(req_id="synthetic")
keys = [make_offload_key(bytes([i])*32, 0) for i in range(5)]

def init(root, revision="test"):
    config = dict(type="PrivateNVMe", module_path="roko_kv", root_dir=root, revision=revision, limit=block*3, n_read_threads=2, n_write_threads=2)
    mapper = FileMapper(root+"/"+revision, "/model", 32, 1, 1, 1, 1, 1, 0, "float16", kv_cache_layout="HND")
    with patch.object(FileMapper, "from_offloading_spec", return_value=mapper):
        tier = SecondaryTierFactory.create_secondary_tier(config, primary, NS(blocks_per_chunk=1))
    tier.blocks.reserve=0
    return tier

def transfer(indices, load=False, valid=True):
    job = NS(job_id=55, is_promotion=load, keys=[keys[i] for i in indices], chunk_ids=indices, materialize=lambda:True, req_context=req)
    (tier.submit_load if load else tier.submit_store)(job)
    tier._pool.wait_idle()
    results=list(tier.get_finished_jobs())
    assert len(results) == 1 and results[0].success == valid, results
    return results[0].transfer_bytes

def exists(i):
    for _ in range(200):
        outcome=tier.lookup(keys[i],req)
        if outcome!=LookupResult.RETRY:
            return outcome==LookupResult.HIT
        tier.on_schedule_end(None)
        time.sleep(0.005)
    raise TimeoutError

with tempfile.TemporaryDirectory() as root:
    tier = init(root)
    try:
        init(root)
        raise AssertionError
    except BlockingIOError:
        pass
    data.cast("B")[:] = b"".join(bytes([42+i])*block for i in range(5))
    assert transfer([0,1,2]) == 3*block
    assert exists(0)
    assert transfer([3]) == block
    assert not exists(1)
    assert transfer([0,2,3]) == 0
    assert len(list(Path(root).rglob("*.bin")))==3
    assert not any(p.stat().st_mode & 0o077 for p in Path(root).rglob("*"))
    tier.shutdown()
    tier = init(root)
    assert exists(0) and exists(3) and not exists(1)
    data.cast("B")[:] = bytes(5*block)
    assert transfer([0,2,3],True)==3*block
    for i in (0,2,3):
        assert bytes(data.cast("B")[i*block:(i+1)*block])==bytes([42+i])*block
    Path(tier.file_mapper.get_file_name(keys[3])).unlink()
    transfer([3],True,False)
    assert not exists(3)
    assert transfer([3]) == block and exists(3)
    tier.blocks.reserve=1<<60
    transfer([4],False,False)
    assert not exists(4)
    tier.shutdown()
    tier = init(root,"new")
    assert not any(exists(i) for i in range(5))
    assert not list(Path(root).rglob("*.bin"))
    tier.shutdown()
    print("PASS native vLLM tiering, LRU, reuse after shutdown, isolation, missing blocks, low disk, permissions, locking")

with tempfile.TemporaryDirectory() as root:
    base = root+"/test_r0/"
    budget=BlockBudget(root,base,block,block*10,0)
    def put(i):
        path=base+"abc/12_g0/"+("%064x"%(i%73))+".bin"
        budget.put([path],[0],data)
        budget.hit(path)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(put,range(500)))
    assert len(budget.files)==10 and set(budget.files)==set(str(p) for p in Path(root).rglob("*.bin"))
    print("PASS concurrent writers, exact 10-block cap")
