import concurrent.futures
import hashlib
import http.client
import json
import os
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
binpath = Path(sys.argv[1] if len(sys.argv) > 1 else "target/release/roko-inference").resolve()
profiles = json.loads((repo / "vllm/profiles.json").read_text())
endpoint = "/v1/chat/completions"


def eventually(check, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.025)
    raise AssertionError("deadline expired")


class Control(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(12)
        self.sock.connect(str(self.path))


class Fixture:
    def __init__(self, root):
        self.root = root
        self.token = secrets.token_hex(32)
        self.auth = {"Authorization": "Bearer " + self.token}
        with socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            self.port = port.getsockname()[1]
        self.runtime = root / "run/roko-vllm"
        self.control = self.runtime / "control.sock"
        self.kv = root / "kv"
        self.env = {
            "HOME": str(root), "FIXTURE": str(root), "XDG_RUNTIME_DIR": str(root / "run"),
            "ROKO_LLM_PORT": str(self.port), "ROKO_LLM_IDLE_SECONDS": "1" if "--bench" not in sys.argv else "0",
            "PATH": str(root) + os.pathsep + os.environ["PATH"],
            "ROKO_INFERENCE_HOME": str(root), "ROKO_MODEL_ROOT": str(root / "weights"),
            "ROKO_KV_ROOT": str(self.kv),
        }
        for tool in ("podman", "nvidia-smi", "findmnt", "lsblk", "hf"):
            (root / tool).symlink_to(repo / "tests/engine.py")
        self.env["ROKO_PROFILES"] = str(root / "fixture-profiles.json")
        models = json.loads((repo / "vllm/profiles.json").read_text())
        for model in models.values():
            model["gpu_min_mib"] = 1024
            for kind in ("fast", "full", "paired_full"):
                if kind in model:
                    model[kind].update(ram_gib=2, floor_gib=2)
        Path(self.env["ROKO_PROFILES"]).write_text(json.dumps(models))
        for model in models.values():
            for field in ("weights", "draft"):
                if field in model:
                    (root / "weights" / model[field]).mkdir(parents=True)
        key = root / "local.key"
        key.write_text(self.token)
        key.chmod(0o600)

    def provision(self):
        def cli(*args):
            return subprocess.run([binpath, *args], env=self.env, capture_output=True, check=True)
        cli("init")
        assert (self.root / "local.key").read_text() == self.token
        cli("fetch", "image")
        for name in profiles:
            cli("fetch", name)
            cli("fetch", name)
        cli("check")
        assert len((self.root / "fetched").read_text().splitlines()) == 5
        print("PASS key preservation, pinned image and idempotent weight provisioning")

    def start(self):
        self.proc = subprocess.Popen([binpath, "serve"], env=self.env, stderr=subprocess.PIPE, text=True)
        eventually(lambda: self.control.exists() or self.proc.poll() is not None)
        assert self.proc.poll() is None

    def stop(self):
        self.proc.terminate()
        _, log = self.proc.communicate(timeout=12)
        assert self.token not in log and "test-secret" not in log
        assert not self.proc.returncode, log

    def ctl(self, route="status", expected=200):
        conn = Control("localhost")
        conn.path = self.control
        conn.request("GET" if route == "status" else "POST", "/" + route)
        response = conn.getresponse()
        data = json.loads(response.read())
        conn.close()
        assert response.status == expected, (route, response.status, data)
        return data

    def open(self, body, headers=None, route=endpoint, method="POST"):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=12)
        conn.request(method, route, body, self.auth if headers is None else headers)
        return conn, conn.getresponse()

    def send(self, body, expected=200, **params):
        conn, response = self.open(body, **params)
        data = response.read()
        conn.close()
        assert response.status == expected, (response.status, data[:150])
        if expected == 200 and not params:
            assert response.headers.get("cache-control") == "no-store"
            assert data == b"data: " + hashlib.sha256(body).hexdigest().encode() + b"\n\ndata: [DONE]\n\n"
        return data


def body(text, model="muse"):
    return json.dumps({"model": model, "messages": [{"role": "user", "content": text}],
                       "cache_salt": "test-secret", "stream": True, "max_tokens": 1000,
                       "tools": [{"type": "function"}]}).encode()


def adaptive_qwen(f):
    fast = profiles["main"]["fast"]["context"]
    full = profiles["main"]["full"]["context"]
    image = json.loads(body("", "qwen"))
    image["max_tokens"] = 16384
    image["messages"][0]["content"] = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A"*1333336}}
    ]
    f.send(json.dumps(image).encode())
    assert f.ctl()["context"] == fast and (f.root / "counted_image").exists()
    f.send(body("promote"*22000, "qwen"))
    assert f.ctl()["context"] == full
    f.send(body("promote"*22000, "qwen"))
    assert f.ctl()["context"] == full
    f.send(body("short again", "qwen"))
    assert f.ctl()["context"] == fast
    f.send(body("overflow", "qwen"))
    assert f.ctl()["context"] == full
    budget = json.loads(body("large explicit budget", "qwen"))
    budget["max_completion_tokens"] = fast
    f.send(json.dumps(budget).encode())
    assert f.ctl()["context"] == full
    f.send(body("short", "qwen"))
    assert f.ctl()["context"] == fast
    run = subprocess.run([sys.executable, "-I", str(repo / "tests/live.py"), "--qwen-speed"],
                         env=f.env, check=True, capture_output=True, text=True, timeout=12)
    results = [json.loads(line) for line in run.stdout.splitlines()]
    assert [row["prompt"] for row in results] == [100, 41250, 41250]
    assert all(row["tokens"] == 128 and row["context"] == fast for row in results)
    f.ctl("unload")
    print("PASS Qwen image-aware counting, explicit output limits, long-context retry and return to GPU")


def test(f):
    f.send(b"{}", 403, headers={})
    f.send(b"{}", 403, headers={**f.auth, "Origin": "null"})
    f.send(b"{}", 403, headers={**f.auth, "Sec-Fetch-Site": "same-origin"})
    f.send(b"{}", 403, headers={"Authorization": "Bearer xyz"})
    f.send(b"{}", 404, route="/sleep")
    f.send(b"{}", 413, headers={**f.auth, "Content-Length": str(65 << 20)})
    f.send(b'{"stream":false,"messages":[],"model":"muse"}', 400)
    f.send(body("x", "bad"), 400)
    catalog = json.loads(f.send(b"", route="/v1/models", method="GET"))
    assert {m["id"] for m in catalog["data"]} == {"qwen", "nemotron", "muse", "qwen4"}
    assert not (f.root / "starts").exists()
    (f.root / "oom").touch()
    f.send(body("hello"))
    assert f.ctl()["context"] == 262144
    assert (f.root / "starts").read_text().splitlines() == ["muse 262144 True"] * 2
    f.send(body("malformed"), 400)
    f.send(body("small" * 53000))
    assert f.ctl()["context"] == 262144
    f.send(body("promote" * 44000))
    assert f.ctl()["context"] == 1048576
    f.ctl("unload")
    f.send(body("overflow"))
    assert f.ctl()["context"] == 1048576
    f.ctl("unload")
    print("PASS private API, raw byte forwarding, OOM retry, tokenization, context promotion and bounded retry")
    first, s1 = f.open(body("hold"))
    second, s2 = f.open(body("hold"))
    assert s1.readline().startswith(b"data:") and s2.readline().startswith(b"data:")
    assert f.ctl()["busy"] == 2
    for route in ("unload", "load/main", "clear-cache"):
        f.ctl(route, 409)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        other = pool.submit(f.send, body("switch", "nemotron"))
        eventually(lambda: f.ctl()["queued"] == 1)
        follow = pool.submit(f.send, body("continue"))
        eventually(lambda: f.ctl()["queued"] == 2)
        s1.close()
        first.close()
        follow.result(timeout=3)
        assert not other.done() and f.ctl()["busy"] == 1
        (f.root / "resume").touch()
        s2.read()
        second.close()
        other.result()
    def parked(name):
        value = f.ctl()["parked"]
        available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) >> 20
        assert value == name or (value is None and available < 6)
        return value == name

    warm = parked("muse")
    f.send(body("wake"))
    parked("nemotron")
    eventually(lambda: f.ctl()["model"] is None and not f.ctl()["switching"], 6)
    idle_warm = parked("muse")
    f.ctl("load/muse")
    f.ctl("clear-cache", 409)
    f.ctl("unload")
    print("PASS stream cancellation, fair queue, two-stream limit, no busy unload, warm switch and idle parking")
    (f.root / "unprotected").touch()
    f.send(body("RAM only", "qwen"))
    f.ctl("unload")
    block = f.kv / "muse-fast" / ("d"*64 + ".bin")
    block.write_bytes(b"x" * 4096)
    keep = block.parent / "untouched.bin"
    keep.write_bytes(b"keep")
    assert f.ctl("clear-cache")["bytes"] == 4096 and not block.exists() and keep.exists()
    assert len((f.root / "starts").read_text().splitlines()) == 8 + (not warm) + (not idle_warm)
    print("PASS RAM-only storage fallback, purge scope and sleeping engine reuse")
    adaptive_qwen(f)
    f.send(body("small", "qwen4"))
    assert f.ctl()["model"] == "qwen4"
    run = subprocess.run([sys.executable, "-I", str(repo / "tests/live.py"), "--qwen-speed", "qwen4"],
                         env=f.env, check=True, capture_output=True, text=True, timeout=12)
    assert [json.loads(line)["model"] for line in run.stdout.splitlines()] == ["qwen4"] * 3
    run = subprocess.run([sys.executable, "-I", str(repo / "tests/live.py"), "--qwen4-context"],
                         env=f.env, check=True, capture_output=True, text=True, timeout=12)
    assert json.loads(run.stdout)["correct"]
    assert f.ctl()["context"] == 262144
    f.ctl("unload")
    (f.root / "low_ram").touch()
    f.send(body("limited memory", "qwen4"))
    assert f.ctl()["context"] == 262144 and not f.ctl()["canSleep"]
    f.send(body("original", "qwen"))
    assert f.ctl()["model"] == "main"
    f.ctl("unload")
    print("PASS independent Qwen 3.8 and Qwen4 routing and full context")


def warm_test(f):
    def pair():
        s = f.ctl()
        return s["ready"] and s["model"] == "muse" and s["parked"] == "nemotron"

    def starts():
        return (f.root / "starts").read_text().splitlines()

    eventually(pair)
    assert starts() == ["muse 262144 True", "nemotron 1048576 True"]
    assert f.ctl()["parkedContext"] == 1048576
    bench = subprocess.run([sys.executable, "-I", str(repo / "tests/live.py"), "--switches", "1"],
                           env=f.env, check=True, capture_output=True, text=True, timeout=12)
    assert bench.stdout.count("switch median") == bench.stdout.count("first token median") == 2
    for _ in range(2):
        f.send(body("hot", "nemotron"))
        f.send(body("hot", "muse"))
    time.sleep(1.4)
    assert pair() and len(starts()) == 2
    boundary = json.loads(body("at-budget " * 27000))
    boundary["max_tokens"] = 32768
    f.send(json.dumps(boundary).encode())
    assert f.ctl()["context"] == 262144 and pair()
    boundary["max_tokens"] += 1
    f.send(json.dumps(boundary).encode())
    assert f.ctl()["context"] == 1048576 and pair()
    f.send(body("promote" * 44000))
    assert f.ctl()["context"] == 1048576 and pair()
    f.send(body("hot", "nemotron"))
    request = json.loads(body("short again"))
    request["max_tokens"] = 32768
    f.send(json.dumps(request).encode())
    assert len(starts()) == 4 and f.ctl()["context"] == 262144 and pair()
    bench = subprocess.run([sys.executable, "-I", str(repo / "tests/live.py"), "--speed", "muse"],
                           env=f.env, check=True, capture_output=True, text=True, timeout=12)
    results = [json.loads(line) for line in bench.stdout.splitlines()]
    assert [row["prompt"] for row in results] == [100, 41250, 41250]
    assert all(row["model"] == "muse" and row["tokens"] == 128 and row["context"] == 262144 for row in results)
    print("PASS Muse returns to GPU decoding and keeps its warm partner")
    f.send(body("temporary", "qwen"))
    assert f.ctl()["model"] == "main" and f.ctl()["parked"] == "muse"
    assert len(starts()) == 5
    eventually(pair)
    assert len(starts()) == 6 and starts()[-1].startswith("nemotron ")
    f.ctl("unload")
    time.sleep(1.4)
    assert not f.ctl()["warmingEnabled"] and not f.ctl()["model"]
    f.ctl("clear-cache")
    f.send(body("after manual unload"))
    eventually(pair)
    assert len(starts()) == 8 and f.ctl()["warmingEnabled"]
    f.ctl("unload")
    (f.root / "fail_warmup").touch()
    f.ctl("load/muse")
    eventually(lambda: len(starts()) == 10 and f.ctl()["ready"])
    time.sleep(1.2)
    assert len(starts()) == 10 and f.ctl()["model"] == "muse"
    f.send(body("still ready"))
    print("PASS benchmark checks and recovery of the active model after failed warmup")
    print("PASS automatic warm pair, no idle eviction, hot swaps, context expansion, Qwen on demand and manual unload")


def warm_qwen4(f):
    def ready():
        s = f.ctl()
        return s["ready"] and s["model"] == "qwen4" and s["parked"] == "muse"

    def starts():
        return [row.split()[0] for row in (f.root / "starts").read_text().splitlines()]

    def windows():
        s = f.ctl()
        assert s["warmingEnabled"] and s["warmFull"] and s["canSleep"]
        assert {s["model"]: s["context"], s["parked"]: s["parkedContext"]} == {"qwen4": 262144, "muse": 1048576}

    eventually(ready)
    windows()
    for model in ("muse", "qwen4", "muse"):
        f.send(body("switch", model))
        assert f.ctl()["model"] == model
        windows()
    assert starts() == ["qwen4", "muse"]
    for profile, model, ctx in (("nemotron", "nemotron", 1048576), ("main", "qwen", 131072)):
        before = starts()
        f.send(body("on demand", model))
        state = f.ctl()
        assert state["model"] == profile and state["context"] == ctx
        assert state["parked"] == "qwen4" and state["parkedContext"] == 262144
        eventually(ready)
        windows()
        assert starts() == before + [model, "muse"]
    f.send(body("temporary", "qwen"))
    f.send(body("before the idle timer", "muse"))
    windows()
    print("PASS Qwen4 and Muse keep full contexts and recover after Nemotron and Qwen 3.8")
    f.ctl("unload")
    (f.root / "crowded").touch()
    before = starts()
    f.ctl("load/qwen4")
    eventually(lambda: len(starts()) >= len(before) + 2)
    eventually(lambda: f.ctl()["ready"] and f.ctl()["model"] == "qwen4" and not f.ctl()["parked"])
    time.sleep(1.3)
    assert starts() == before + ["qwen4", "muse"]
    f.send(body("still available", "qwen4"))
    print("PASS warmup backs off when resuming the primary would evict its partner")


def bench(f):
    client = http.client.HTTPConnection("127.0.0.1", f.port, timeout=12)
    for size in (1024, 65536, 524288):
        payload = body("benchmark" + "x"*size)
        values = []
        for _ in range(125):
            start = time.perf_counter_ns()
            client.request("POST", endpoint, payload, f.auth)
            response = client.getresponse()
            assert response.status == 200 and response.read().endswith(b"data: [DONE]\n\n")
            values.append((time.perf_counter_ns() - start) / 1e6)
        values = sorted(values[25:])
        print(f"{size//1024} KiB padding   p50 {statistics.median(values):.3f} ms   p95 {values[94]:.3f} ms")
    client.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        fixture = Fixture(Path(d))
        if "--bench" not in sys.argv:
            fixture.provision()
        try:
            fixture.start()
            (bench if "--bench" in sys.argv else test)(fixture)
        finally:
            fixture.stop()
    if "--bench" not in sys.argv and int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) >= 6 << 20:
        with tempfile.TemporaryDirectory() as d:
            fixture = Fixture(Path(d))
            fixture.env["ROKO_WARM_MODELS"] = "muse,nemotron"
            try:
                fixture.start()
                warm_test(fixture)
            finally:
                fixture.stop()
        with tempfile.TemporaryDirectory() as d:
            fixture = Fixture(Path(d))
            fixture.env.update(ROKO_WARM_MODELS="muse,nemotron", ROKO_WARM_FULL="1", ROKO_WARM_KV_GIB="1")
            try:
                fixture.start()
                eventually(lambda: fixture.ctl()["ready"] and fixture.ctl()["parked"] == "nemotron")
                for name in ("nemotron", "muse"):
                    fixture.send(body("small", name))
                    state = fixture.ctl("load/" + name)
                    assert state["warmFull"] and state["context"] == state["parkedContext"] == 1048576
                assert len((fixture.root / "starts").read_text().splitlines()) == 2
                fixture.ctl("load/nemotron")
                state=fixture.ctl("load/main")
                assert state["model"]=="main" and state["parked"]=="muse"
                eventually(lambda: fixture.ctl()["ready"] and fixture.ctl()["parked"] == "nemotron")
                assert fixture.ctl()["context"] == fixture.ctl()["parkedContext"] == 1048576
                assert [s.split()[0] for s in (fixture.root / "starts").read_text().splitlines()] == ["muse","nemotron","qwen","nemotron"]
                print("PASS preserve primary on Qwen entry from the secondary")
                print("PASS full-context startup and two-way resume without relaunch")
            finally:
                fixture.stop()

        with tempfile.TemporaryDirectory() as d:
            fixture = Fixture(Path(d))
            fixture.env.update(ROKO_WARM_MODELS="qwen4,muse", ROKO_WARM_FULL="1", ROKO_WARM_KV_GIB="1")
            try:
                fixture.start()
                warm_qwen4(fixture)
            finally:
                fixture.stop()
