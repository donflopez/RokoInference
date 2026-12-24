#!/usr/bin/env python3
import hashlib
import json
import os
import signal
import socketserver
import sys
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

root = Path(os.environ["FIXTURE"])
args = sys.argv[1:]
tool = Path(sys.argv[0]).name
if tool == "hf":
    command, name, revision, sha, local, path = args
    dest = Path(path)
    assert (command, revision, local) == ("download", "--revision", "--local-dir")
    assert dest == root / "weights" / name / sha and len(sha) == 40
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "config.json").write_text("{}")
    (dest / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "a.safetensors"}}))
    (dest / "a.safetensors").write_bytes(b"fixture")
    with (root / "fetched").open("a") as log:
        print(name, sha, file=log)
    sys.exit()
if tool == "nvidia-smi":
    available = 24000
    if (root / "sleeping-qwen4").exists():
        available = 21938
    if list(root.glob("awake-*")):
        available = 1300
    if (root / "crowded").exists() and len(list(root.glob("sleeping-*"))) == 2:
        available = 20000
    print(available)
    sys.exit()
if tool == "findmnt":
    print("/dev/mock")
    sys.exit()
if tool == "lsblk":
    print("disk" if (root / "unprotected").exists() else "crypt")
    sys.exit()
if args[:2] == ["container", "exists"]:
    sys.exit(1)
if args[:2] == ["image", "exists"]:
    sys.exit(0)
assert args[0] == "run"
assert args[args.index("--network") + 1] == "none"
assert "--pull=never" in args and "--log-driver=none" in args
assert "--no-enable-log-requests" in args
if "--offload-group-size" in args:
    assert any("pinned_max_round_threshold_mb:1" in arg for arg in args)
model = args[args.index("--served-model-name") + 1]
warm = os.getenv("ROKO_WARM_MODELS", "").split(",")
if model == "muse":
    assert args[args.index("--tool-call-parser") + 1] == "roko_muse"
    assert args[args.index("--reasoning-parser") + 1] == "muse"
    assert args[args.index("--tool-parser-plugin") + 1] == "/roko_muse.py"
    assert any(a.endswith(":/roko_muse.py:ro") for a in args)
    assert args[args.index("--chat-template") + 1] == "/tmp/roko_muse.jinja"
else:
    assert "--tool-parser-plugin" not in args
if model == "qwen4":
    assert args[args.index("--tool-call-parser") + 1] == "qwen4"
    assert args[args.index("--reasoning-parser") + 1] == "qwen4"
    assert "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64" in args
    assert "--trust-remote-code" in args
    assert "/qwen4-start.py" in args and "/draft-start.py" not in args
    assert "embed_tokens" in args and "visual" in args
    if "--enable-sleep-mode" in args:
        assert "--speculative-config" in args
        assert ("--engram-config.disk_offload" in args) == (model in warm)
        assert ("--engram-config.cpu_offload" in args) == (model not in warm)
        if (root / "low_ram").exists():
            sys.exit("fixture memory pressure")
    else:
        assert "--speculative-config" not in args and "--engram-config.disk_offload" in args
else:
    assert "--trust-remote-code" not in args
limit = int(args[args.index("--max-model-len") + 1])
sock_dir = next(a.split(":")[0] for a in args if a.endswith(":/sockets:rw"))
running = root / ("awake-" + model)
if "--enable-sleep-mode" in args:
    if (root / "unprotected").exists():
        assert "--kv-offloading-size" in args and "--kv-transfer-config" not in args
        assert not any(a.endswith(":/kv:rw") for a in args)
    else:
        opts = json.loads(args[args.index("--kv-transfer-config") + 1])
        assert opts["kv_connector_extra_config"]["secondary_tiers"][0]["type"] == "PrivateNVMe"
        cap = 1 if "ROKO_WARM_KV_GIB" in os.environ and model in warm else 2
        assert opts["kv_connector_extra_config"]["cpu_bytes_to_use"] == cap << 30
with (root / "starts").open("a") as log:
    print(model, limit, "--enable-sleep-mode" in args, file=log)
if (root / "oom").exists():
    (root / "oom").unlink()
    sys.exit("CUDA out of memory")
if model == "nemotron" and (root / "fail_warmup").exists():
    sys.exit("fixture startup failure")
running.touch()
sleeping = root / ("sleeping-" + model)


def stop(*_):
    running.unlink(missing_ok=True)
    sleeping.unlink(missing_ok=True)
    sys.exit(0)


signal.signal(signal.SIGTERM, stop)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, data, status=200):
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply({"data": [{"id": model, "max_model_len": limit}]})
        else:
            self.reply({})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path.startswith("/sleep?"):
            assert "reset_connector=false" in self.path
            running.unlink()
            sleeping.touch()
            return self.reply({"status": "sleeping"})
        if self.path == "/wake_up":
            sleeping.unlink()
            running.touch()
            return self.reply({"status": "awake"})
        if self.path == "/tokenize":
            if b"image_url" in body:
                assert b"data:image/png;base64," in body and json.loads(body)["tools"]
                (root / "counted_image").touch()
            if b"at-budget" in body:
                return self.reply({"count": 225280})
            if b"promote" in body:
                return self.reply({"count": 300000 if model == "muse" else 170000})
            return self.reply({"count": 261300 if b"Sky Harbor" in body else 3000})
        assert self.path == "/v1/chat/completions"
        assert running.exists()
        assert self.headers.get("Authorization") is None
        if b"overflow" in body and limit <= (262144 if model == "muse" else 131072):
            return self.reply({"error": "maximum context length"}, 400)
        if b"malformed" in body:
            return self.reply({"error": "invalid tool"}, 400)
        if b"Return the six-digit code alone" in body:
            code = json.loads(body)["messages"][1]["content"].split("The code is ")[1][:6]
            event = {"choices": [{"delta": {"content": code}}], "usage": {"prompt_tokens": 500}}
            data = b"data: " + json.dumps(event).encode() + b"\n\n"
        elif b"Sky Harbor" in body:
            assert model == "qwen4" and limit == 262144
            text = json.loads(body)["messages"][0]["content"]
            code = text.split("Sky Harbor is ")[1][:6]
            count = text.count(" stone") + text.count(" water")
            event = {"choices": [{"delta": {"content": code}}], "usage": {"prompt_tokens": count}}
            data = b"data: " + json.dumps(event).encode() + b"\n\n"
        elif b"The following is padding." in body:
            value = json.loads(body)
            assert model in ("muse", "qwen", "qwen4") and value["min_tokens"] == value["max_tokens"] == 128
            if model == "muse":
                assert value["chat_template_kwargs"] == {"reasoning_effort": "low"}
            count = value["messages"][0]["content"].count(" blue")
            event = {"choices": [{"delta": {"content": "x"}}]}
            usage = {"usage": {"prompt_tokens": count, "completion_tokens": 128}}
            data = (b"data: " + json.dumps(event).encode() + b"\n\n") * 128
            data += b"data: " + json.dumps(usage).encode() + b"\n\n"
        elif b"benchmark" in body[:128]:
            data = b"data: ok\n\n"
        else:
            data = b"data: " + hashlib.sha256(body).hexdigest().encode() + b"\n\n"
        end = b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data) + len(end)))
        self.end_headers()
        self.wfile.write(data)
        if b"hold" in body[:512]:
            for _ in range(400):
                if (root / "resume").exists():
                    break
                time.sleep(0.02)
        self.wfile.write(end)


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


with Server(str(Path(sock_dir) / "engine.sock"), Handler) as server:
    server.serve_forever()
