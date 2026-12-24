import argparse
import http.client
import json
import os
import re
import runpy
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
    start = time.monotonic()
    first, answer, usage = None, "", {}
    for event in stream(body, token):
        usage = event.get("usage") or usage
        if event.get("choices"):
            delta = event["choices"][0].get("delta") or {}
            if first is None and any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                first = time.monotonic() - start
            answer += delta.get("content") or ""
    if first is None or re.findall(r"\d{6}", answer) != [str(code)]:
        raise RuntimeError("Model returned an incorrect code")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    print(f"{model} correct, first token {first:.3f} s, cached {cached} of {usage['prompt_tokens']}", flush=True)
    return cached, first


def stream(body, token):
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
    client = http.client.HTTPConnection("127.0.0.1", int(os.getenv("ROKO_LLM_PORT", "18001")), timeout=900)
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
            yield event
        else:
            raise RuntimeError("Incomplete stream")
    finally:
        client.close()


class Control(http.client.HTTPConnection):
    def connect(self):
        root = os.getenv("ROKO_INFERENCE_RUNTIME") or Path(os.getenv("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "roko-vllm"
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(Path(root) / "control.sock"))


def control(target=None, allow_active=False):
    client = Control("localhost", timeout=760)
    try:
        client.request("POST" if target else "GET", "/load/" + target if target else "/status")
        response = client.getresponse()
        status = json.loads(response.read())
        if response.status != 200 or not status["ready"] or (not allow_active and (status["busy"] or status["queued"])):
            raise RuntimeError("Wait for an idle, ready service")
        if not allow_active and set(status["warmModels"] or []) != {status["model"], status["parked"]}:
            raise RuntimeError("Both preferred engines must stay resident")
        return status
    finally:
        client.close()


def speed(token, model):
    salt = secrets.token_hex(32)
    for padding in (100, 41250, 41250):
        before = control(allow_active=True)
        if before["busy"] or before["queued"]:
            raise RuntimeError("Wait for an idle engine")
        text = "The following is padding." + " blue" * padding
        text += "\nWrite a long Python implementation of a CSV parser with tests. Start your code now."
        request = {
            "model": model, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"reasoning_effort": "low"} if model == "muse" else {"enable_thinking": False},
            "cache_salt": salt,
            "temperature": 0, "max_tokens": 128, "min_tokens": 128, "ignore_eos": True,
            "messages": [{"role": "user", "content": text}],
        }
        start = time.monotonic()
        times, usage = [], {}
        for event in stream(request, token):
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                if any(choice["delta"].get(k) for k in ("content", "reasoning", "reasoning_content")):
                    times.append(time.monotonic())
        after = control(allow_active=True)
        if after["profiles"][after["model"]]["id"] != model or after["busy"] or after["queued"]:
            raise RuntimeError("Another request interrupted the benchmark")
        if len(times) < 2 or usage.get("completion_tokens") != 128:
            raise RuntimeError("Expected 128 generated tokens in a streaming response")
        print(json.dumps({
            "model": model, "context": after["context"], "prompt": usage["prompt_tokens"],
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "first_s": round(times[0] - start, 3), "total_s": round(time.monotonic() - start, 3),
            "tokens": usage["completion_tokens"], "tps": round(127 / (times[-1] - times[0]), 2),
        }), flush=True)


def qwen4_context(token):
    before = control(allow_active=True)
    if before["busy"] or before["queued"]:
        raise RuntimeError("Wait for an idle engine")
    code = str(100000 + secrets.randbelow(900000))
    text = ("Remember the value in the document.\n" + " stone" * 123421
            + f"\nThe recovery number for Sky Harbor is {code}.\n" + " water" * 137850
            + "\nReturn just the six digits of the Sky Harbor recovery number.")
    body = {
        "model": "qwen4", "stream": True, "stream_options": {"include_usage": True},
        "temperature": 0, "cache_salt": secrets.token_hex(32), "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": text}],
    }
    start = time.monotonic()
    answer, usage = "", {}
    for event in stream(body, token):
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            answer += choice["delta"].get("content") or ""
    after = control(allow_active=True)
    correct = re.findall(r"\d{6}", answer) == [code]
    prompt = usage.get("prompt_tokens", 0)
    print(json.dumps(dict(model="qwen4", context=after["context"], prompt=prompt,
                          correct=correct, seconds=round(time.monotonic() - start, 3))), flush=True)
    if not correct or not 260000 < prompt < 262144 or after["context"] != 262144 or after["model"] != "qwen4":
        raise RuntimeError("Qwen4 full-window retrieval failed")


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
    mode.add_argument("--speed", "--qwen-speed", nargs="?", const="qwen", choices=("muse", "qwen", "qwen4"),
                      help="Measure short, 41K and cached decoding")
    mode.add_argument("--qwen4-context", action="store_true", help="Retrieve a random number in a 261K Qwen4 prompt")
    mode.add_argument("--coding", nargs="?", const="muse", metavar="MODEL", help="Run coding fixtures on a loaded model (default muse)")
    parser.add_argument("--pause", action="store_true", help="Wait for a manual engine reload after the first request")
    args = parser.parse_args()
    home = Path(os.getenv("ROKO_INFERENCE_HOME", Path.home() / ".local/share/roko-vllm"))
    token = (home / "local.key").read_text().strip()
    if args.speed:
        if args.pause:
            parser.error("--speed cannot be paused")
        speed(token, args.speed)
        raise SystemExit
    if args.qwen4_context:
        if args.pause:
            parser.error("--qwen4-context cannot be paused")
        qwen4_context(token)
        raise SystemExit
    if args.coding:
        if args.pause:
            parser.error("--coding cannot be paused")
        suite = runpy.run_path(str(Path(__file__).with_name("coding.py")))
        suite["benchmark"](lambda body: stream(body, token), lambda: control(allow_active=True), args.coding)
        raise SystemExit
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
