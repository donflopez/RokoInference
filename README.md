# RokoInference

A private, single-GPU inference service for Linux. One Rust binary runs the OpenAI-compatible streaming endpoint, schedules requests, manages rootless vLLM containers and provides the `roko-llm` CLI. RokoBot is one client. Other local clients can use the same API.

The example [profiles](vllm/profiles.json) target an RTX 4090 with 24 GiB of VRAM and a host with 64 GiB of RAM. The [vLLM bundle](vllm/README.md) contains the pinned runtime reference, model revisions, cache extension and startup adapter. The Rust binary embeds those files. Weights, bearer credentials, compiled kernels and cache blocks stay on the machine.

## Run on a new host

Use a Linux x86-64 user account with Rust stable, rootless Podman, NVIDIA drivers, the NVIDIA CDI GPU device, `nvidia-smi`, util-linux and a systemd user manager. The optional [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) downloads weights. Check access and licensing for each model first. Downloads can be tens of GiB per model.

```bash
cargo build --locked --release
target/release/roko-inference fetch image
target/release/roko-inference fetch muse
target/release/roko-inference fetch nemotron
target/release/roko-inference fetch main
target/release/roko-inference check
scripts/test-vllm
scripts/install
systemctl --user enable --now roko-llm.service
roko-llm status
```

Fetch just the profiles you want to use. `check` validates the entire selected profile file. Each fetch reuses existing complete model files or the exact installed image. Model serving never fetches missing assets. For a smaller installation set `ROKO_PROFILES` to an absolute path to a JSON file containing the desired subset. Keep the same settings in the shell and the user service.

The installer creates a private key if one is missing and preserves an existing key. It installs the executable, a `roko-llm` symlink and a systemd user unit. Previous binaries and the unit are saved under `~/.local/state/roko-inference/`. To run in the foreground use `roko-inference init` once and `roko-inference serve`.

### Updating an existing installation

Wait until `roko-llm status` reports zero active and queued requests. Stop on any error, including a busy response.

```bash
roko-llm unload
systemctl --user stop roko-llm.service
scripts/install
systemctl --user start roko-llm.service
roko-llm load muse
```

The previous Node service uses the same port, key, control socket, model paths and cache layout. To roll back while idle, unload and stop the unit, restore the backed-up executable or CLI and service file to their original locations, run `systemctl --user daemon-reload` and start the unit. Keep the previous service files for rollback. The installer does not modify RokoBot or its database.

## Using the service

| CLI profile | API model ID | Ordinary context | Maximum context | Host KV budget | Disk limit |
| --- | --- | ---: | ---: | ---: | ---: |
| `muse` | `muse` | 131,072 | 1,048,576 | 2 / 8 GiB | 8 / 16 GiB |
| `nemotron` | `nemotron` | 1,048,576 | 1,048,576 | 2 GiB | 12 GiB |
| `main` | `qwen` | 65,536 | 262,144 | 2 / 6 GiB | 4 / 8 GiB |

The budgets separated by a slash apply to ordinary and full windows in that order. Input, tools, images and generated tokens share the context. RokoBot keeps its existing `/model` aliases. Clients choose the model in each request.

| Command | Effect |
| --- | --- |
| `roko-llm status` | Show loaded and parked models, context, queue and free GPU memory |
| `roko-llm load muse full` | Load the largest window explicitly |
| `roko-llm load nemotron` | Load or wake Nemotron |
| `roko-llm cache` | Show disk budgets and reused tokens by tier since each engine started |
| `roko-llm unload` | Release idle models while keeping disk blocks |
| `roko-llm clear-cache` | After unloading, delete the configured profiles' KV blocks |
| `roko-llm logs` | Show recent systemd logs |
| `roko-llm image` | Print the pinned OCI image reference |

### Client integration

Base URL `http://127.0.0.1:18001/v1`. Use the bearer token in `~/.local/share/roko-vllm/local.key` through your client's secret configuration. Browser-origin requests are refused. Keep this endpoint private. The control socket under `$XDG_RUNTIME_DIR/roko-vllm/` is available only to the local user.

- `GET /v1/models` lists configured model IDs and maximum windows. It does not load weights.
- `POST /v1/chat/completions` accepts OpenAI-compatible JSON with `stream` set to `true`. Responses are server-sent events. The router forwards the original request bytes, including tools, template options and cache salts.
- For a multi-user client, supply an unpredictable `cache_salt` stable only within one trusted session. The client owns identity and authorization. RokoBot already supplies its own session salt when local caching is enabled. Omitting it allows identical prefixes to share a cache.
- To measure reuse, request `stream_options.include_usage` and inspect `usage.prompt_tokens_details.cached_tokens`. Disk-tier counters include reads satisfied by Linux's page cache.

For a working client example, run [the live probe](tests/live.py) on an idle service with `python3 -I tests/live.py muse`. It uses the local key and sends three synthetic prompts with different answers. It checks for zero reuse with a new salt, a hit with the same salt and zero reuse after rotating it. This uses the GPU and can switch the active model. Use the API ID `qwen` for the `main` profile.

To test persistent reuse, add `--pause`. Once paused, run `roko-llm unload` in another terminal and reload the same model and window, for example `roko-llm load muse full` if the first request ran in the full window. Continue the probe and check `roko-llm cache` for disk-tier reads.

### Runtime behavior

One model runs on the GPU. A second can remain parked in host RAM. The scheduler permits two simultaneous streams and 32 waiting jobs. A stream holds its slot until completion or cancellation. Up to six same-model follow-ups can pass a waiting switch within 12 seconds. The 650 ms grace period after a response is skipped when the requested engine is already parked with a large enough window. A single body is limited to 64 MiB with a shared 256 MiB admission budget.

Large prompts can trigger token counting and one retry with the full profile. The larger Muse and Qwen profiles move some weights through RAM and can decode more slowly. On GPU allocation failure the service can retry once before using a GPU-only fallback without the extra cache tiers. Low memory may evict a parked model. Idle parking defaults to 900 seconds. The disk cache has no time-based expiry.

### Keeping two engines warm

Set `ROKO_WARM_MODELS=muse,nemotron` in the service environment for a dedicated GPU. These are profile names. On startup the service loads Muse, parks its weights in RAM, starts Nemotron and switches back to Muse if resources permit. Incoming chats take priority between loads. Cold starts already in progress run to completion.

The normal idle timer leaves this pair resident. Qwen starts only on request and may displace one engine. After 60 quiet seconds (or the configured positive idle timeout if shorter), the service restores the pair. `roko-llm unload` suspends this policy until the next load, chat or service restart. Use it to free VRAM for another application.

The pair starts with Muse at 131,072 tokens and Nemotron at 1,048,576. Long requests still promote Muse to 1,048,576 and Qwen to 262,144. A larger window may require a cold reload or eviction. If the expanded profile prevents the pair from fitting, an idle engine can return to its ordinary window. No request is shortened to keep another engine warm. The service checks available RAM before parking, releases the parked engine below 6 GiB available and backs off after a failed background start.

Run `roko-llm status` to see both loaded windows. Once both are idle, `python3 -I tests/live.py --switches 3` times three round trips using the control socket, then three more using short synthetic chat requests with fresh salts. It checks the answer and reports median and range in each direction. First-token measurements include switching, prompt processing and any reasoning tokens that arrive first. The test stops if a competing request or eviction changes the expected pair.

### Configuration

Use `~/.config/roko-inference/environment` for the systemd service. Export the same overrides for CLI and foreground use. Use absolute paths and private directories. Restart the idle service after changes.

| Variable | Default |
| --- | --- |
| `ROKO_MODEL_ROOT` | `~/models/vllm` |
| `ROKO_PROFILES` | Embedded [profiles](vllm/profiles.json) |
| `ROKO_INFERENCE_HOME` | `~/.local/share/roko-vllm` |
| `ROKO_INFERENCE_RUNTIME` | `$XDG_RUNTIME_DIR/roko-vllm` |
| `ROKO_BUILD_CACHE` | `~/.cache/roko-vllm` |
| `ROKO_KV_ROOT` | `~/.cache/roko-vllm-kv` |
| `ROKO_LLM_PORT` | `18001` on IPv4 loopback |
| `ROKO_LLM_IDLE_SECONDS` | `900`, or `0` to keep the active model loaded |
| `ROKO_WARM_MODELS` | Unset for on-demand loading. Set two comma-separated profile names to retain a pair |

## Testing and performance

```bash
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
python3 -I tests/system.py target/release/roko-inference
python3 -I tests/system.py target/release/roko-inference --bench
scripts/test-vllm
```

The system test uses temporary credentials, simulated downloads, synthetic requests and an isolated HTTP engine on Unix sockets. It exercises parking with a reduced memory budget when at least 6 GiB of RAM is available. The router benchmark sends 25 warmups and 100 measured requests per size over a persistent loopback connection. It measures end-to-end router and fixture latency, excluding model computation. The container tests use the pinned image offline and require no GPU.

On the development PC, the median of three runs gave the following p50 latencies against the same fixture. Real prompt prefill, model startup and decoding are separate costs.

| Prompt padding | Previous Node service | Rust release |
| --- | ---: | ---: |
| 1 KiB | 0.657 ms | 0.083 ms |
| 64 KiB | 0.762 ms | 0.142 ms |
| 512 KiB | 2.496 ms | 0.999 ms |
