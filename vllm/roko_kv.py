import fcntl
import os
import re
import shutil
import threading
from collections import OrderedDict
from contextlib import suppress

from vllm.v1.kv_offload.base import LookupResult
from vllm.v1.kv_offload.tiering.fs.io import batch_store_block
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager, _JobRecord


class BlockBudget:
    def __init__(self, root, prefix, block, limit, reserve):
        self.root = root
        self.block = block
        self.capacity = limit // block
        self.reserve = reserve
        self.writer = threading.Lock()
        self.lock = threading.Lock()
        existing = []
        for directory, _, files in os.walk(root, topdown=False):
            for name in files:
                if not re.fullmatch(r"[0-9a-f]{64}\.bin(?:_[0-9a-f]{32}\.tmp)?", name):
                    continue
                path = os.path.join(directory, name)
                stat = os.lstat(path)
                if path.startswith(prefix) and name.endswith(".bin") and stat.st_size == block and not os.path.islink(path):
                    existing.append((stat.st_mtime_ns, path))
                else:
                    os.unlink(path)
            if directory != root:
                with suppress(OSError):
                    os.rmdir(directory)
        self.files = OrderedDict.fromkeys(p for _, p in sorted(existing))
        self.trim(0, set())

    def hit(self, path):
        with self.lock:
            if path not in self.files:
                return False
            self.files.move_to_end(path)
            return True

    def trim(self, extra, protect):
        while len(self.files) + extra > self.capacity:
            with self.lock:
                victim = next(path for path in self.files if path not in protect)
                del self.files[victim]
            try:
                os.unlink(victim)
            except FileNotFoundError:
                pass
            except OSError:
                with self.lock:
                    self.files[victim] = None
                raise
            with suppress(OSError):
                os.rmdir(os.path.dirname(victim))

    def put(self, paths, offsets, view):
        with self.writer:
            missing = {p for p in paths if not self.hit(p) or not os.path.isfile(p)}
            with self.lock:
                for path in missing:
                    self.files.pop(path, None)
            if not missing:
                return 0
            if len(set(paths)) > self.capacity or shutil.disk_usage(self.root).free < self.reserve + len(missing) * self.block:
                raise OSError("NVMe KV cache reached its space limit")
            self.trim(len(missing), set(paths))
            try:
                count = batch_store_block(paths, view, offsets, self.block, False)
            except Exception:
                with self.lock:
                    for path in missing:
                        if os.path.isfile(path) and os.path.getsize(path) == self.block:
                            self.files[path] = None
                raise
            with self.lock:
                self.files.update(dict.fromkeys(paths))
            return count


class PrivateNVMe(FileSystemTierManager):
    def __init__(self, root_dir, limit, revision, **kwargs):
        self.owner = os.open(root_dir, os.O_DIRECTORY | os.O_NOFOLLOW)
        fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            super().__init__(root_dir=os.path.join(root_dir, revision), **kwargs)
            self._use_o_direct = False
            self.blocks = BlockBudget(root_dir, self.file_mapper.base_path + "_r0/", self._block_size, limit, 64 << 30)
        except BaseException:
            os.close(self.owner)
            raise

    def lookup(self, key, req_context):
        if not self.blocks.hit(self.file_mapper.get_file_name(key)):
            return LookupResult.MISS
        return super().lookup(key, req_context)

    def submit_store(self, job_metadata):
        job_id = job_metadata.job_id
        record = self._job_records[job_id] = _JobRecord(job_metadata)
        paths = [self.file_mapper.get_file_name(key) for key in job_metadata.keys]
        offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]

        def store():
            record.transferred_blocks = self.blocks.put(paths, offsets, self._primary_kv_view)

        self._pool.enqueue_store(job_id, 1, [store])

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            if self.owner is not None:
                os.close(self.owner)
                self.owner = None
