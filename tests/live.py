import argparse
import http.client
import json
import os
import re
import secrets
import socket
import statistics
import time
from pathlib import Path


def probe(model, token, salt, code, repeats=1300):
    prefix = "Blue pencil, green notebook, white desk, clear window. " * repeats
    body = {
        "model": model, "stream": True, "stream_options": {"include_usage": True},
        "temperature": 0, "max_tokens": 256, "cache_salt": salt,
        "chat_template_kwargs": {"reasoning_effort": "low"} if model == "muse" else {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": "Return the six-digit code alone."},
            {"role": "user", "content": prefix + f"\nThe code is {code}. What is the code?"},
        ],
    }
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
    client = http.client.HTTPConnection("127.0.0.1", int(os.getenv("ROKO_LLM_PORT", "18001")), timeout=900)
    start = time.monotonic()
    first, answer, usage = None, "", {}
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Chat failed with HTTP {response.status}")
        for line in response:
            if line.strip() == b"data: [DONE]":
                break
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError("Error in stream")
            usage = event.get("usage") or usage
            if event.get("choices"):
                delta = event["choices"][0].get("delta") or {}
                if first is None and any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                    first = time.monotonic() - start
                answer += delta.get("content") or ""
        else:
            raise RuntimeError("Incomplete stream")
    finally:
        client.close()
    if first is None or re.findall(r"\d{6}", answer) != [str(code)]:
        raise RuntimeError("Model returned an incorrect code")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    print(f"{model} correct, first token {first:.3f} s, cached {cached} of {usage['prompt_tokens']}", flush=True)
    return cached, first


class Control(http.client.HTTPConnection):
    def connect(self):
        root = os.getenv("ROKO_INFERENCE_RUNTIME") or Path(os.getenv("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "roko-vllm"
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(Path(root) / "control.sock"))


def control(target=None):
    client = Control("localhost", timeout=760)
    try:
        client.request("POST" if target else "GET", "/load/" + target if target else "/status")
        response = client.getresponse()
        status = json.loads(response.read())
        if response.status != 200 or not status["ready"] or status["busy"] or status["queued"]:
            raise RuntimeError("Wait for an idle, ready service")
        if not status["warmModels"] or set(status["warmModels"]) != {status["model"], status["parked"]}:
            raise RuntimeError("Both preferred engines must stay resident")
        return status
    finally:
        client.close()


def switches(token, rounds):
    initial = control()
    pair = [initial["parked"], initial["model"]]
    for kind in ("switch", "first token"):
        samples = {name: [] for name in pair}
        for target in pair * rounds:
            before = control()
            if before["parked"] != target:
                raise RuntimeError("Unexpected model change")
            if kind == "switch":
                start = time.monotonic()
                after = control(target)
                elapsed = time.monotonic() - start
            else:
                model = before["profiles"][target]["id"]
                _, elapsed = probe(model, token, secrets.token_hex(32), 100000 + secrets.randbelow(900000), 32)
                after = control()
            if after["model"] != target or after["context"] != before["parkedContext"]:
                raise RuntimeError("Unexpected model or context")
            samples[target].append(elapsed)
            print(f"{kind} to {target} {elapsed:.3f} s", flush=True)
        for target, values in samples.items():
            print(f"{target} {kind} median {statistics.median(values):.3f} s, range {min(values):.3f}–{max(values):.3f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("model", nargs="?", help="API model ID")
    mode.add_argument("--switches", type=int, metavar="ROUNDS", help="Benchmark both warm models in each direction")
    parser.add_argument("--pause", action="store_true", help="Wait for a manual engine reload after the first request")
    args = parser.parse_args()
    home = Path(os.getenv("ROKO_INFERENCE_HOME", Path.home() / ".local/share/roko-vllm"))
    token = (home / "local.key").read_text().strip()
    if args.switches is not None:
        if args.pause or not 1 <= args.switches <= 50:
            parser.error("use --switches with 1 to 50 rounds and no --pause")
        switches(token, args.switches)
        raise SystemExit
    salt = secrets.token_hex(32)
    if probe(args.model, token, salt, 682157)[0] != 0:
        raise RuntimeError("Unexpected cache hit with a fresh salt")
    if args.pause:
        input("Unload and reload the same profile and window, then press Enter. ")
    if probe(args.model, token, salt, 345928)[0] <= 0:
        raise RuntimeError("Expected matching cached tokens")
    if probe(args.model, token, secrets.token_hex(32), 196374)[0] != 0:
        raise RuntimeError("Unexpected cache hit after salt rotation")
