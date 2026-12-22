import argparse
import http.client
import json
import os
import re
import secrets
import time
from pathlib import Path


def probe(model, token, salt, code):
    prefix = "Blue pencil, green notebook, white desk, clear window. " * 1300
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
    return cached


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="API model ID")
    parser.add_argument("--pause", action="store_true", help="Wait for a manual engine reload after the first request")
    args = parser.parse_args()
    home = Path(os.getenv("ROKO_INFERENCE_HOME", Path.home() / ".local/share/roko-vllm"))
    token = (home / "local.key").read_text().strip()
    salt = secrets.token_hex(32)
    if probe(args.model, token, salt, 682157) != 0:
        raise RuntimeError("Unexpected cache hit with a fresh salt")
    if args.pause:
        input("Unload and reload the same profile and window, then press Enter. ")
    if probe(args.model, token, salt, 345928) <= 0:
        raise RuntimeError("Expected matching cached tokens")
    if probe(args.model, token, secrets.token_hex(32), 196374) != 0:
        raise RuntimeError("Unexpected cache hit after salt rotation")
