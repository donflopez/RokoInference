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
target/release/roko-inference fetch qwen4
target/release/roko-inference check
scripts/test-vllm
scripts/test-vllm --muse
scripts/test-vllm --qwen4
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
| `muse` | `muse` | 262,144 | 1,048,576 | 2 / 8 GiB | 8 / 16 GiB |
| `nemotron` | `nemotron` | 1,048,576 | 1,048,576 | 2 GiB | 12 GiB |
| `main` | `qwen` | 131,072 | 262,144 | 2 / 6 GiB | 4 / 8 GiB |
| `qwen4` | `qwen4` | 262,144 | 262,144 | 2 GiB | 8 GiB |

The budgets separated by a slash apply to ordinary and full windows in that order. These are the on-demand budgets. In a warm pair, each model caps its host KV allocation at the ordinary amount to reserve RAM for both sets of weights. Input, tools, images and generated tokens share the context. RokoBot keeps its existing `/model` aliases. Clients choose the model in each request.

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

The router asks the active vLLM tokenizer to count large requests and image inputs, including the chat template and tool definitions. It allows for the requested reply plus 4,096 tokens of headroom. A large image payload can fit in a small context. If counting is unavailable, the engine validates the prompt. A context error can trigger one retry with the full profile. The larger Muse and Qwen profiles move some weights through RAM and can decode more slowly. On GPU allocation failure the service can retry once before using a smaller memory budget without the extra cache tiers. Low memory may evict a parked model. Idle parking defaults to 900 seconds. The disk cache has no time-based expiry.

### Muse Glimmer on a 24 GiB GPU

For faster generation, use `ROKO_WARM_FULL=0` with a warm pair or load Muse on demand. The ordinary profile keeps the text decoder and draft model on the GPU, uses CUDA graphs and reserves 1,968 MiB for the KV cache. vLLM maps the vision encoder, adapter and projection from host RAM. Image prompts can incur additional transfer time. The 1,048,576-token profile moves weights through RAM and uses eager execution. Both use the same DFlash assistant, tool parser and chat template.

In RokoBot, keep `context_limit = 1048576` and set `max_output_tokens = 32768` on the Muse entry. This is a per-reply allowance including reasoning. With 4,096 tokens of headroom the ordinary window can fit 225,280 input tokens, including tools and images. Larger inputs or output budgets select the full window. Each change of window can require a cold load and a fresh prefill. The next request that fits returns to the ordinary window. Setting `ROKO_WARM_FULL=1` keeps the configured pair on full windows when memory permits.

Use `python3 -I tests/live.py --speed muse` on an idle engine to time short, fresh 41K and repeated 41K prompts. It requests 128 tokens at temperature zero with low reasoning effort. Use `python3 -I tests/live.py --coding muse` for the scored tasks.

### Qwen 3.8 on a 24 GiB GPU

The ordinary Qwen profile keeps the weights in VRAM and allows CUDA graphs. Its GPU KV budget is 2,688 MiB. The 262,144-token profile keeps 5 GiB of GPU KV and streams some weights over PCIe. The 65,536-token fallback runs with a smaller GPU KV budget and no external cache connector.

Set `max_output_tokens = 16384` on the Qwen entry in the RokoBot server configuration. Keep `context_limit = 262144`. The reply limit covers one generation, including reasoning. Other clients may request a larger reply explicitly. At 16,384 reply tokens, up to 110,592 prompt tokens fit in the ordinary profile with the router's headroom. A longer prompt promotes Qwen automatically. The next request that fits switches back, which can take a cold load. Windows have distinct disk caches.

On an idle service run `python3 -I tests/live.py --qwen-speed` for a short prompt, a roughly 41K-token prompt and a repeated prefix. It reports the loaded context, cached input tokens, time to first text including any model switch, total elapsed seconds and decode tokens per second. Each sample requests 128 tokens at temperature zero with thinking disabled. The test uses the local GPU and sends no conversation content.

### Qwen4 on a 24 GiB GPU

The `qwen4` profile serves the [W4A16 AutoRound checkpoint](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) on demand. The download is about 42.3 GB. When Qwen4 runs on demand, its FP8 n-gram table occupies about 19.1 GiB of RAM. The warm profile reads those rows from the checkpoint and lets Linux cache them in available RAM. Mapped input embeddings and vision weights free another 1.78 GiB of VRAM. The active experts, three-token MTP drafting and a 2,224 MiB NVFP4 KV cache run on the GPU. Text, images, tools, thinking and the answer share a single 262,144-token window.

The model needs almost the entire GPU. When configured on demand, Qwen4 may release both preferred engines and needs at least 34 GiB of available host RAM at startup. The scheduler restores the preferred pair after the quiet interval. If the ordinary engine cannot start, the fallback uses a disk-backed n-gram table, omits drafting and the external prompt cache, and keeps the 262,144-token window. It reads rows from the checkpoint files and may benefit from the OS page cache. Prompt cache storage is independent.

Use the RokoInference connection for discovery. For a short RokoBot selector with thinking controls, give the local model entry the name and ID `qwen4`, a context limit of 262144, a reply limit of 16384 and a maximum of two images. Set `chat_template_kwargs.enable_thinking` to false for off, or set `chat_template_kwargs.reasoning_effort` to `low`, `high` or `xhigh`. Keep the original `main` entry with ID `qwen` for Qwen 3.8.

On an idle service, run `roko-llm load qwen4`, then `python3 -I tests/live.py --qwen-speed qwen4`. Use `python3 -I tests/live.py --qwen4-context` to retrieve a fresh random number from the middle of a synthetic prompt longer than 260,000 tokens.

### Keeping two engines warm

For Qwen4 and Muse, configure the user service in `~/.config/roko-inference/environment` and restart it when the queue is idle.

```ini
ROKO_WARM_MODELS=qwen4,muse
ROKO_WARM_FULL=1
ROKO_WARM_KV_GIB=1
```

The first profile loads first and has priority for remaining in RAM during other work. Qwen4 needs the most free VRAM at startup. The service targets 262,144 tokens for Qwen4 and 1,048,576 for Muse. One engine runs on the GPU while the other sleeps in host RAM. The pair uses Qwen4’s disk-backed n-gram table with three-token MTP drafting and the external prompt cache. The cold fallback also uses a disk-backed table but omits drafting and the external cache.

Nemotron and Qwen 3.8 start on request. A request for a third model can evict one or both engines. The scheduler attempts to restore the preferred pair after 60 quiet seconds or the configured positive idle timeout if shorter. A request for Muse before that interval can start its full window when memory is available. Chats take priority between loads. Cold starts already in progress run to completion.

To keep Muse and Nemotron warm instead, use `ROKO_WARM_MODELS=muse,nemotron`. Both target 1,048,576 tokens with `ROKO_WARM_FULL=1`. Both Qwen models then start on demand. With `ROKO_WARM_FULL=0`, Muse targets 262,144 tokens in either pair and expands on demand. `roko-llm unload` suspends automatic warmup until the next load, chat or service restart.

The bundled warm profiles reserve 2 GiB of RAM each for prompt caching by default. On a 64 GiB host, set `ROKO_WARM_KV_GIB=1` to free another 2 GiB for the weight backups and other applications. This caps only the two warm engines' host buffers. GPU cache sizes, disk budgets and context limits stay unchanged. Long repeated prefixes may need more disk reads or prefill.

Long requests can still promote Muse to 1,048,576 and Qwen to 262,144. A larger window may require a cold reload or eviction. If the expanded profile prevents the pair from fitting, an idle engine can return to its ordinary window. No request is shortened to keep another engine warm. Before parking, the service estimates the host memory required for weights and runtime state, excluding the GPU KV allocation vLLM discards. It releases the parked engine below 6 GiB available. If a background start fails or resuming the primary evicts its partner, it defers further warmup for five minutes. Requests can still trigger a load.

Confirm both windows with `roko-llm status` before timing switches. The configured pair alone does not confirm that both engines fit. Once both are idle, `python3 -I tests/live.py --switches 3` times three round trips using the control socket, then three more using short synthetic chat requests with fresh salts. It checks the answer and reports median and range in each direction. First-token measurements include switching, prompt processing and any reasoning tokens that arrive first. The test stops if a competing request or eviction changes the expected pair.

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
| `ROKO_WARM_FULL` | `0` for ordinary warmup, `1` to prefer full windows during warmup |
| `ROKO_WARM_KV_GIB` | Unset for the ordinary profile budget. Set a cap of 1–512 GiB per warm model |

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

The system test uses temporary credentials, simulated downloads, synthetic requests and an isolated HTTP engine on Unix sockets. It exercises parking with a reduced memory budget when at least 6 GiB of RAM is available. The router benchmark sends 25 warmups and 100 measured requests per size over a persistent loopback connection. It measures end-to-end router and fixture latency, excluding model computation. The container tests use the pinned image offline and require no GPU. The optional Muse tests use the downloaded tokenizer.

For live coding tests, load a model and run `python3 -I tests/live.py --coding MODEL` using the API ID. Omitting the ID selects Muse. The 19 tasks exercise nine direct file operations and ten tasks through the nested `call_tool` interface. Each task gets a temporary directory, a fresh cache salt, low reasoning effort where supported, temperature zero and a fixed seed. The harness sends streaming requests through the authenticated local router. It verifies the resulting text and JSON, compares Python syntax trees and checks SQL results on a restricted in-memory fixture. It accepts only the assigned file and tool operations. It runs no generated Python or shell code. The harness checks for competing requests and model switches between tasks. Each result records the loaded window and any parked engine.

On the development PC, the median of three runs gave the following p50 latencies against the same fixture. Real prompt prefill, model startup and decoding are separate costs.

| Prompt padding | Previous Node service | Rust release |
| --- | ---: | ---: |
| 1 KiB | 0.657 ms | 0.083 ms |
| 64 KiB | 0.762 ms | 0.142 ms |
| 512 KiB | 2.496 ms | 0.999 ms |

### Coding on the RTX 4090

One pass per model used the same 19 tasks on a 24 GiB GPU with 64 GiB of host RAM. Each run started with one engine loaded and no other traffic. Times include the tool round trips and exclude model loading. These small file edits and SQL reports test tool use and correctness. They do not measure large repository changes.

| Model | Loaded window | Direct tools | Nested tools | Passed | Suite time | Median task |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 | 1,048,576 | 8/9 | 8/10 | 16/19 | 191.18 s | 8.23 s |
| Qwen4 35B A3B | 262,144 | 9/9 | 6/10 | 15/19 | 11.68 s | 0.47 s |
| Nemotron | 1,048,576 | 9/9 | 3/10 | 12/19 | 52.00 s | 1.54 s |
| Qwen 3.8 | 131,072 | 9/9 | 2/10 | 11/19 | 116.65 s | 3.48 s |

Qwen4 took 45.35 s to load cold. It missed the nested CLI edit and three SQL reports covering ranking, sequence gaps and retries. It retrieved a six-digit value from the middle of a 261,332-token prompt in 17.67 s. This checks that the window can be used. Long-context coding accuracy needs separate evaluation.

### Muse Glimmer decoding on the RTX 4090

Each row uses the same synthetic Python coding prompt and 128 generated tokens per window with `tests/live.py --speed muse`. Both runs used the authenticated local router, 1 GiB of host KV and no competing requests. The 1M run kept Muse on its full window. The 256K run kept Nemotron parked. Each timing is one sample after model startup.

| Prompt | 1M decode | 256K decode | Time to first token | Total time |
| --- | ---: | ---: | ---: | ---: |
| 275 tokens | 12.80 tokens/s | 170.08 tokens/s | 0.982 → 0.133 s | 10.91 → 0.88 s |
| 41,425 tokens, fresh | 8.27 tokens/s | 72.63 tokens/s | 23.007 → 16.835 s | 38.36 → 18.59 s |
| 41,425 tokens, 41,216 cached | 7.93 tokens/s | 69.38 tokens/s | 1.355 → 0.246 s | 17.36 → 2.08 s |

The 256K profile finished the same 19 coding tasks in 23.65 s with a median of 0.88 s. It passed 8/9 direct and 9/10 nested tasks, missing the build number and the SQL sequence gaps. The earlier 1M run above took 191.18 s. One run per window gives limited evidence about accuracy.

The warm pair took 72 s to start. One round trip measured 1.65 s to Nemotron and 1.62 s back to Muse. A separate round trip with fresh prompts gave first tokens in 1.71 s and 1.84 s respectively. The image probe identified a solid red image. With Qwen4 as the partner, the same machine could load both 256K windows but evicted Muse on returning to Qwen4.

### Qwen4 n-gram placement

Both runs used three-token drafting, the same mapped embeddings and 256 output tokens per request. Short decode speed is the median of three samples. The long prompt and the cached repeat were each sampled once. The OS page cache was available to the NVMe run.

| N-gram table | Short decode | Fresh 41,296-token prompt to first token | Fresh decode | Repeat to first token |
| --- | ---: | ---: | ---: | ---: |
| RAM | 286.84 tokens/s | 2.623 s | 302.22 tokens/s | 0.152 s |
| NVMe | 288.27 tokens/s | 3.116 s | 269.67 tokens/s | 0.182 s |

Both repeats reused 39,168 tokens. Short decode speeds were similar. RAM is the default because the longer prompt started faster. Forcing the low-memory fallback disabled drafting and the external prompt cache. It returned the correct result on a fresh 261,332-token retrieval test in 20.59 s and decoded a short 128-token stream at 146 tokens/s.

### Qwen 3.8 decoding on the RTX 4090

The table compares the same Qwen3.8-27B-INT4 checkpoint under two loaded profiles. Each row is a single 128-token synthetic stream per profile, measured at the engine socket with no other requests running. Total time includes prefill and generation. The 131,072-token engine took 28.11 seconds to load before these samples.

| Prompt | 262,144 with CPU offload | 131,072 on GPU | Total time before → after |
| --- | ---: | ---: | ---: |
| 135 tokens | 7.78 tokens/s | 53.63 tokens/s | 16.51 → 2.45 s |
| 41,285 tokens, fresh | 7.58 tokens/s | 45.71 tokens/s | 36.96 → 22.91 s |
| 41,285 tokens, 39,936 cached | 7.58 tokens/s | 45.67 tokens/s | 17.77 → 3.74 s |

A second run through the authenticated router measured 53.60, 45.66 and 45.65 tokens/s at 131,072. The fresh 41K prompt needed about 20 seconds of prefill on both profiles. Long requests that need the 262,144-token profile still incur weight transfers during decoding.

### Live switching on the RTX 4090

In this earlier run Muse and Nemotron both reported 1,048,576 tokens. A restart took about 66 seconds to get both engines ready, including the first weight backups. Four round trips per measurement with `python3 -I tests/live.py --switches 4` produced the following results. Each chat used a fresh salt and verified a different six-digit answer.

| Destination | Median switch | Median time to first token including switch | First-token range | Prompt tokens |
| --- | ---: | ---: | ---: | ---: |
| Nemotron | 1.502 s | 1.614 s | 1.577–1.620 s | 425 |
| Muse | 1.412 s | 2.349 s | 2.343–2.450 s | 556 |

All eight chats answered correctly. These numbers cover short synthetic requests with no competing work. In a previous run, the first Nemotron chat took 6.161 seconds. A cold Qwen request took 30.732 seconds to its first token. After Qwen finished, the pair recovered automatically and Muse reused 15,616 of 15,772 tokens from the prior synthetic prompt.
