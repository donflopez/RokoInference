# Reusing the vLLM runtime

This directory travels with RokoInference. [engine.json](engine.json) identifies the [official vLLM container](https://docs.vllm.ai/en/latest/deployment/docker/) by OCI manifest digest, local image ID and source revision. [profiles.json](profiles.json) pins the target and draft model revisions. [The Rust launcher](../src/vllm.rs) runs the verified local image ID with `--pull=never`, no container network, read-only model mounts and a private Unix socket. The model server and its administrative endpoints never bind to a host TCP port.

The Python adapters run inside the pinned container. The Rust build embeds them and writes private copies under the runtime directory when the service starts. The host serving path uses Rust, Podman and the NVIDIA driver tools. No host vLLM or Python environment is needed to serve preinstalled assets.

## Components

- [roko_kv.py](roko_kv.py) extends vLLM's [filesystem secondary tier](https://docs.vllm.ai/en/stable/api/vllm/v1/kv_offload/tiering/fs/manager/). It uses the [tiering connector](https://docs.vllm.ai/en/latest/api/vllm/v1/kv_offload/tiering/spec/) to pass blocks through RAM and keeps a bounded disk cache per profile. The largest full-window RAM budget is 8 GiB. The six disk budgets total 56 GiB of block payload plus metadata. New writes stop when they would drop available filesystem space below 64 GiB.
- [draft-start.py](draft-start.py) validates the pinned source files and applies memory and DFlash changes inside each disposable container. The Muse assistant shares vocabulary weights with the target. Its external store retains the complete sliding window needed by the loader. The Marlin change avoids a large temporary allocation when loading quantized weights. The adapter does not modify the base image or model files.
- The switcher uses [level-one sleep](https://docs.vllm.ai/en/latest/features/sleep_mode/) and keeps the offload connector alive. A later engine process can recover matching blocks from its profile's disk directory. Linux can satisfy filesystem reads from RAM.

For the [warm pair](../README.md#keeping-two-engines-warm), the scheduler limits the full profile's host KV staging buffer to the ordinary profile's budget. For Muse this reduces the buffer from 8 GiB to 2 GiB. The optional `ROKO_WARM_KV_GIB` caps both windows of each warm profile and reduces the host startup memory check by the same amount saved. The 16 GiB Muse disk limit and the GPU context allocation stay the same. The launcher limits rounding and caching of large pinned host allocations for profiles with layer offload. If the PyTorch build changes, check the `pinned_max_round_threshold_mb` and `pinned_max_cached_size_mb` allocator options before updating the pin.

Treat KV blocks as sensitive data. The launcher enables the disk tier only on a private directory where the mounted block device reports type `crypt`. Other layouts, including unrecognized encrypted volumes, fall back to RAM. The cache contains tensors and layout metadata. The service does not store prompt or response transcripts. Keep the runtime, build cache, KV directory and local key out of version control.

## Muse Glimmer 1.5 tool calls

The Muse profile uses the vLLM `muse` reasoning parser. [roko_muse.py](roko_muse.py) extends the matching `MuseEngineToolParser` with a [triggered JSON constraint](https://xgrammar.mlc.ai/docs/latest/structural_tag/structural_tag_api.html). The base parser respects declared string arguments including JSON file contents, numbers and booleans written as text.

For automatic tool choice with an object-valued `call_tool.input`, the constraint starts at the ATEM opening tag for `input` and requires a JSON object before its closing tag. It leaves ordinary text and other parameters free. A client-supplied response format, structured output or conflicting `input` type disables the rule. Tool implementations still validate names, schemas and permissions. A truncated or incomplete call must never be executed.

At startup the Muse container checks the shipped template digest and builds a private copy using the pinned tokenizer's control tokens. Literal source text such as `<|`, `<image>` and `<video>` survives the round trip. Real image parts still produce the model's patch token. No downloaded files are overwritten. Recheck the tokenizer and the template when changing model revisions.

Run `scripts/test-vllm --muse` with the pinned Muse tokenizer present for the offline parser, prompt and grammar regression tests.

## Qwen4 memory and tool support

The pinned model uses Qwen’s tokenizer and processor code from the read-only checkpoint. The container cannot fetch code at runtime. Run `scripts/test-vllm --qwen4` after fetching the weights to verify the source hashes, reasoning controls, literal text in tool output, both parsers and the model adapter.

With `map_qwen4_embeddings`, [qwen4-start.py](qwen4-start.py) verifies the exact vLLM implementation before registering its input embedding with the built-in CPU offloader inside the disposable container. The `visual` and `embed_tokens` parameter filters keep vision and input lookup tables in host RAM. Leave the output projection and routed experts on the GPU. The sparse indexer uses a 64 MiB prefill workspace. Changing the pinned image requires reviewing the module digest and rechecking the full context on the intended GPU.

## Profiles

Copy [profiles.json](profiles.json) outside the checkout and set `ROKO_PROFILES` to its absolute path. Treat the file as trusted service configuration. The keys are CLI aliases. Each model has a unique API `id`. The `weights` and optional `draft` paths are relative to `ROKO_MODEL_ROOT`. The bundled fetch command expects `owner/model/40-character-commit`. Use a new revision path when changing weights, tokenizer files or templates.

The argument list expands `@id` to the API model name and `@window` to the selected maximum length and window flags. `full` is required. `fast` is the ordinary profile for shorter prompts. `paired_full` can supply an alternative memory budget and flags for a member of the configured warm pair. It replaces `full` before the host cache cap is applied and must preserve the same token limit. Qwen4 uses this to select disk-backed n-gram lookups while retaining MTP and cache tiering. `fallback` supplies a reduced-memory startup option. A fallback with the same context as `full` also applies to full-window startup failures. A full request always keeps its requested maximum. Set `prefer_fast` to true on a profile with a smaller `fast` window to return to it after a longer request. Omit it to reuse the loaded window until the next switch. For the two configured warm models, `ROKO_WARM_FULL=1` overrides `prefer_fast` so a small request can reuse a full window. `ram_gib`, `disk_gib`, `floor_gib` and `gpu_min_mib` control offload budgets and startup checks. `checkpoint` controls optional sliding-window retention. Use the pinned adapter only for the model families covered by the tests.

The storage namespace includes the image ID, absolute model paths and effective model flags, followed by vLLM's cache layout and content hashes. Moving the models to a different absolute path can cause a cold cache. Never share a writable cache directory between unrelated deployments. Eviction is least-recently-used within a running process. On restart the budget reconstructs its order using file modification times. Salt rotation, eviction, profile changes or history compaction may require fresh prefill.

## Updating the pin

1. Choose a compatible upstream OCI manifest and record its image ID, source commit and Python module location in `engine.json`.
2. Review the startup transformations and external tier interface against that exact image. Recheck the source hashes after reviewing each change. The adapter refuses unexpected source files.
3. Rebuild and run `roko-inference fetch image`, then `scripts/test-vllm`. This uses a disposable, network-disabled container with synthetic inputs. The missing-file and low-space cases intentionally generate I/O failures.
4. On an idle GPU, exercise all configured profiles, tokenization, sleep and wake. Send two synthetic requests sharing an identical prefix and session salt but different suffixes, unloading and reloading the engine between them. Check answers and the NVMe token counter. Repeat with a different salt and verify zero reuse.
5. With both warm windows loaded, run `python3 -I tests/live.py --switches 4`. Check that neither engine restarts. Request the third profile from both directions and check that the pair returns after the quiet interval.

The vLLM extension interface is experimental. Keep the upstream image pin, Python adapters and tests in the same revision. Check the model providers' licensing and access terms before distributing any model files.
