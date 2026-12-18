# ClusterChat

[![Live demo](https://img.shields.io/badge/demo-clusterchat.io-7022d6)](https://clusterchat.io/chat)
[![npm](https://img.shields.io/badge/npx-clusterchat-cb3837)](cli/README.md)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0-0b0b0c)](LICENSE)

Distributed LLM inference across browsers and terminals over WebGPU and WebRTC. Pool VRAM across multiple machines to load models directly from Hugging Face, chat in the browser, or expose local OpenAI and Anthropic APIs for coding agents.

[Try the demo](https://clusterchat.io/chat) · [Start a private cluster](https://clusterchat.io/create) · [CLI documentation](cli/README.md)

![Demo showing four peers pooling GPU memory across browser chats and coding agents while surviving a peer disconnect](docs/img/demo-agents.gif)

## Quick start

### Browser

Open [clusterchat.io/chat](https://clusterchat.io/chat) to join the public demo, or go to [clusterchat.io/create](https://clusterchat.io/create) to start a private cluster with a preset (`Qwen3.8-27B` q8, `Qwen3.5-4B` q8) or any supported Hugging Face repository. Share the resulting invite link; each peer chooses how much VRAM to lend (or `0` to chat only). Everyone gets an independent chat session running in parallel.

### CLI and coding agents

The [`clusterchat`](cli/README.md) CLI (Node 18+) joins a cluster from a terminal to expose local Anthropic and OpenAI-compatible APIs, lend a GPU headlessly via Dawn (Vulkan, D3D12, or Metal), or both. Run it with `npx` (keep `@latest` so `npx` does not reuse a cached version) or install globally via `npm install -g clusterchat`.

Copy the invite link from your cluster page's **Invite** card and connect:

```bash
npx clusterchat@latest connect '<invite link>'
```

Keep the invite link in quotes; unquoted, the shell splits it at `&` and joins a different, empty cluster. To test against the public demo instead, run `npx clusterchat@latest connect demo`.

You can also specify a mode directly:

```bash
npx clusterchat@latest connect '<invite link>' --no-lend             # API bridge only
npx clusterchat@latest connect '<invite link>' --lend 20 --no-bridge # headless GPU peer (caches weights on disk)
```

With `connect` running, point an agent at the local bridge from another terminal:

```bash
npx clusterchat@latest setup opencode --write   # add the cluster to ./opencode.json
npx clusterchat@latest claude                   # launch Claude Code (requires a 32K-context cluster)
```

Any Anthropic Messages or OpenAI Chat Completions client can target the local bridge. Run one `connect` instance per concurrent agent so requests execute in parallel rather than queueing. See [cli/README.md](cli/README.md) for all flags, dashboard controls, and authentication options.

> [!NOTE]
> Individual chat histories stay in each user's browser (IndexedDB), but every GPU peer in a cluster processes the tokens for active requests. Only invite peers you trust, and do not send sensitive data or private code to the public demo.

## How it works

![Architecture diagram showing four peers holding overlapping layer ranges and communicating via a signaling server and WebRTC relay](docs/img/how-it-works.svg)

ClusterChat splits a model into sequential positions (embedding, transformer blocks, and LM head) and distributes contiguous ranges across connected peers (browsers or CLI nodes):

- **Pipeline execution over WebRTC:** For each token, the residual stream travels peer to peer over WebRTC datachannels in `f16`, rounded after each block so outputs are bit-identical regardless of how layers are split. Each peer executes its layers using hand-written WebGPU kernels, and the peer holding the head samples the next token.
- **Direct Hugging Face loading:** Supported models load directly in the browser or CLI, quantize to `q8` on the fly, and pin to an exact commit hash in the invite link so all peers load identical weights. MoE models support offloading inactive experts to RAM or disk.
- **Fault tolerance:** Layer ranges overlap across peers when spare VRAM is available. There is no fixed host; if a peer disconnects mid-generation, the upstream peer replays the lost step to another holder, or the requesting client rebuilds the session from its token history.
- **Multi-user sessions and prefix caching:** Up to 64 peers can join a cluster (4K–32K context, paged `int8` KV cache). Conversations remain cached in memory across turns, and common prefixes (such as a coding agent's ~8,000-token system prompt) are computed once and shared across sessions.
- **Speculative decoding:** Prompt lookup combined with the model's multi-token prediction (MTP) head verifies up to 7 draft tokens per cluster round-trip without changing the sampled output.
- **Signaling and privacy:** The invite code lives in the URL fragment (`/chat#mesh=<code>`) and is never sent to the server. WebRTC handshakes are signed with a key derived from that code, and traffic routes through a relay by default so peers do not expose IP addresses to each other. The signaling server assigns ranges and relays SDP offers/answers; it never sees prompts, replies, or activations.

## Supported models and browsers

### Models

Text-only, byte-level BPE checkpoints (`f32`, `f16`, `q8`, plus MXFP4/FP8 for DeepSeek-V4.1) in the following families:

- **Llama 3.x / SmolLM2** (`llama`, dense)
- **Qwen 2 / 3 / 3.5 / 3.8** (`qwen2`, `qwen3`, `qwen3_moe`, `qwen3_next`, `qwen3_5`, `qwen3_5_moe` — dense and MoE, Gated DeltaNet hybrid layers, MTP draft head)
- **Qwen 4** (`qwen4_moe`, `qwen4_exp` — Gated DeltaNet / QSA sparse attention, 4-stream hyper-connections, PLE table, MoE with RAM/disk expert offloading)
- **DeepSeek-V4.1** (`deepseek_v41`, e.g., `DeepSeek-V4.1-Flash-1214` 763B — MXFP4 routed experts with RAM/disk offloading, Engram tables, 4-stream hyper-connections, DSpark speculative drafter)

See [docs/model.md](docs/model.md#supported-architectures) and [docs/deepseek-v41.md](docs/deepseek-v41.md) for the exact architecture and kernel specifications.

### Browsers

| Browser | GPU lending supported on |
|---|---|
| Chrome, Edge 113+ | Windows, macOS, ChromeOS, Android (Linux may require enabling WebGPU in `chrome://flags`) |
| Safari 26+ | macOS, iPhone, iPad |
| Firefox | Windows (141+), Apple Silicon macOS (145+) |

Any modern browser can join a cluster to chat without lending a GPU.

## Benchmarks

### DeepSeek-V4.1-Flash (763B) over WAN

`DeepSeek-V4.1-Flash-1214` (763B total, ~17B active) served across eight rented 24 GB consumer GPUs (4x RTX 4090, 4x RTX 3090; ~$3.5–$4/hr total) spanning five European countries (France, Spain, Slovakia, the Netherlands, Serbia) over direct WebRTC (`--lend max --pipelined --no-relay`). Routed MXFP4 experts and both 101.5 GB Engram tables were held in system RAM; dense weights were quantized online to `q8`.

| Configuration | Single-chat decode |
|---|--:|
| Unspeculated baseline | 1.1 tok/s |
| Pipelined DSpark speculation | 1.5 tok/s |
| + SCTP `maxBurst=0` | 4.3 tok/s |
| + V8 semi-space 128 MB | **5.3 tok/s** |

Best single-chat run generated 165 tokens in 30.5 s (4.8x over baseline) with chats driven from browser tabs. Profiling showed GPUs were active for ~10% of compute time, with cross-border RTT and per-hop CPU encoding as the main bottlenecks. See the full write-up at [clusterchat.io/blog/deepseek-v41-consumer-wan](https://clusterchat.io/blog/deepseek-v41-consumer-wan).

### Chat throughput

`Qwen3.8-27B` (q8) on two RTX 3090s, either in a single machine or split across two machines over the internet (France to Spain, 28 ms RTT):

| Workload | Single PC (2x RTX 3090) | Two PCs, France ↔ Spain (28 ms) |
|---|--:|--:|
| 1 user | **19.7 tok/s** | **8.1 tok/s** |
| 12 concurrent users | **~7 tok/s** | **~5 tok/s** |

On code and structured lists (greedy decoding), single-user throughput across the two remote PCs reaches **14.5 tok/s**.

<details>
<summary>Measurement methodology and full chat results</summary>

Measured with [`tools/load.mjs`](tools/load.mjs), replies up to 128 tokens, default settings.

**12 concurrent users** arriving over 30 seconds, 3 turns each. Median per-chat speed by number of active prompts:

| Active prompts | 1 | 2 | 3–4 | 5–8 | 9–16 |
|---|--:|--:|--:|--:|--:|
| Single PC | 13.9 tok/s | 4.9 tok/s | 7.2 tok/s | 7.1 tok/s | – |
| Two PCs | 9.0 tok/s | 6.3 tok/s | 5.9 tok/s | 4.0 tok/s | 5.0 tok/s |

All 36 replies completed. Aggregate cluster throughput was 19.1 tok/s (single PC) and 16.0 tok/s (two PCs).

**Single user** (6 questions, overall run speed):

| Configuration | Speculation off | Speculation on (default) |
|---|--:|--:|
| Single PC | – | 19.7 tok/s |
| Two PCs | 6.5 tok/s | 8.1 tok/s |
| Two PCs, code and lists (greedy) | 6.5 tok/s | 14.5 tok/s |

Speculation verifies up to 7 drafted tokens per round-trip with identical output ([details](docs/architecture.md#speculative-decoding)).

```bash
# Single user (add --no-spec or --greedy for other columns)
node tools/load.mjs --url <cluster url> --users 1 --turns 6 --tokens 128

# 12 concurrent users
node tools/load.mjs --url <cluster url> --users 12 --ramp 30 --turns 3 --think 10 --tokens 128
```

</details>

### Coding agents

Concurrent `opencode` sessions running against `Qwen3.8-27B` (q8) on two RTX 3090s (16K context, each agent working in its own repository). With shared KV prefix caching enabled, scaling from 1 to 8 agents increases median continuation TTFT from 2.4 s to 3.6 s and aggregate throughput by 70%; across all 16K and 32K runs, 82/82 tasks passed with zero malformed tool calls across 544 requests.

| Concurrent `opencode` sessions | 1 | 2 | 4 | 8 |
|---|--:|--:|--:|--:|
| Continuation TTFT (median) | 2.4 s | 3.1 s | 2.8 s | **3.6 s** |
| New session first-turn TTFT (median) | 21 s | 22 s | 27 s | **33 s** |
| Per-agent generation speed | 12.7 tok/s | 9.9 tok/s | 3.8 tok/s | **1.6 tok/s** |
| Aggregate cluster output (run average) | 5.2 tok/s | 7.3 tok/s | 8.5 tok/s | **8.9 tok/s** |
| Tasks passed | 5 / 5 | 4 / 4 | 8 / 8 | **16 / 16** |

All latencies are medians and include queue wait time.

<details>
<summary>Measurement methodology and full agent results</summary>

`Qwen3.8-27B` (q8) on two RTX 3090s in one rented machine (one GPU per browser tab, each holding half the model), private cluster with 32 slots in memory. `opencode` 2.2.5 with one `clusterchat connect` per session running on a separate machine over the relay. Single-session runs execute 5 tasks (bug fix, code Q&A, add function + test, cross-file rename, multi-step shell task). Multi-session runs (2, 4, 8) execute the bug fix and shell tasks per session.

| Context | Agents | Continuation TTFT (p50) | New session TTFT (p50) | All requests TTFT (p50 / p95) | Per-agent speed | Aggregate output | Tasks passed | Time / task (p50) | Retried |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16K | 1 | 2.4 s | 21 s | 6.2 / 21.5 s | 12.7 tok/s | 5.2 tok/s | 5/5 | 59 s | 0 |
| 16K | 2 | 3.1 s | 22 s | 5.5 / 34.7 s | 9.9 tok/s | 7.3 tok/s | 4/4 | 197 s | 0 |
| 16K | 4 | 2.8 s | 27 s | 5.5 / 50.6 s | 3.8 tok/s | 8.5 tok/s | 8/8 | 223 s | 0 |
| 16K | 8 | 3.6 s | 33 s | 6.5 / 41.6 s | 1.6 tok/s | 8.9 tok/s | 16/16 | 475 s | 15 |
| 32K | 1 | 2.4 s | 22 s | 5.8 / 22.2 s | 11.1 tok/s | 5.9 tok/s | 5/5 | 82 s | 0 |
| 32K | 2 | 5.5 s | 31 s | 5.9 / 35.0 s | 8.8 tok/s | 8.9 tok/s | 4/4 | 115 s | 0 |
| 32K | 4 | 2.8 s | 32 s | 4.4 / 37.5 s | 4.0 tok/s | 9.2 tok/s | 8/8 | 135 s | 2 |
| 32K | 8 | 2.9 s | 44 s | 5.1 / 48.7 s | 1.6 tok/s | 10.2 tok/s | 16/16 | 317 s | 18 |

*New session TTFT* reflects reusing 7,168 cached system-prompt tokens (~100 s cold without prefix sharing). *Retried* counts requests rejected while busy that `opencode` automatically retried. The 32K run happened to take fewer agent turns for the same tasks, so lower task times do not indicate faster inference at 32K.

Sharing a single `clusterchat connect` across four `opencode` sessions also passed 8/8 tasks (median 374 s at 16K, 263 s at 32K), with requests serialized at the bridge (37–39 s median wait).

```bash
# Single session, all 5 tasks
node tools/cli.opencode.mjs '<invite link>' --ctx 16k --levels 1

# 2, 4, and 8 concurrent sessions (one connect each)
node tools/cli.opencode.mjs '<invite link>' --ctx 16k --levels 2,4,8 --tasks fix,shell

# 4 sessions sharing one connect
node tools/cli.opencode.mjs '<invite link>' --ctx 16k --levels 4 --tasks fix,shell --shared
```

</details>

## Comparison

Projects that distribute LLM inference across machines or run models in a browser (based on each project's documentation as of October 2026):

| Project | Runtime | Distributed execution | Installation | Multi-user |
|---|---|---|---|---|
| **ClusterChat** | Browser (WebGPU) or CLI | WebRTC (relayed by default), tolerates peer drops | None in browser; `npx` for CLI | Parallel chats + Anthropic/OpenAI APIs |
| [Pooled](https://github.com/Nehanth/pooled) | Browser (WebGPU) | WebRTC (direct, relay fallback) | None | Single shared chat, one request at a time |
| [Petals](https://github.com/bigscience-workshop/petals) | Native Python | Volunteer layers, routes around drops | `pip`, PyTorch | Per-client sessions (last commit 2024-08-25) |
| [exo](https://github.com/exo-explore/exo) | Native (MLX; Linux CPU) | RDMA over Thunderbolt 5 on Macs | macOS app or build from source | OpenAI-compatible API |
| [llama.cpp RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | Native | Remote ggml devices (trusted LAN) | Build with `-DGGML_RPC=ON` | Via `llama-server` |
| [distributed-llama](https://github.com/b4rtaz/distributed-llama) | Native (CPU, exp. Vulkan) | Tensor parallel (power-of-2 nodes) | C++ build + Python launcher | Not stated |
| [Mesh LLM](https://github.com/Mesh-LLM/mesh-llm) | Native (Rust, llama.cpp) | Over QUIC | Install script, Homebrew, or package | OpenAI-compatible API |
| [WebLLM](https://github.com/mlc-ai/web-llm) | Browser (WebGPU) | No (full model in one tab) | None for users | No |
| [Transformers.js](https://github.com/huggingface/transformers.js) | Browser or Node (ONNX) | No | None for users | No |

Trade-offs: ClusterChat runs one model per cluster, assumes trusted peers, and is licensed under AGPL-3.0.

## Limitations

- **One model per cluster:** Switching models requires starting a new cluster at [clusterchat.io/create](https://clusterchat.io/create).
- **Shared throughput:** Aggregate output grows with concurrent sessions, while per-session generation speed decreases (e.g., ~1.6 tok/s per agent at 8 concurrent sessions on two RTX 3090s).
- **Trusted peers:** There is no cryptographic verification that a peer executed its layers honestly.
- **FIFO scheduling:** Each peer processes jobs in a single queue, so a long prefill can briefly delay other sessions sharing that peer.
- **Rare stalled replies:** Earlier load tests saw 1–3 replies stall for ~5 minutes before completing; recent runs had none, though the underlying cause is not yet fixed.
- **Server-visible metadata:** The signaling and relay servers observe cluster membership and timing, though never prompts, replies, or activations.

See [Known gaps](docs/architecture.md#failures) in `docs/architecture.md` for the full list.

## Self-hosting

Prerequisites: Node.js, Python 3, [Caddy](https://caddyserver.com/), and a WebGPU-capable browser.

```bash
git clone https://github.com/l-wn/ClusterChat && cd ClusterChat
npm install
pip install -r tools/requirements.txt

# Convert a small model and configure the checkpoint
python tools/convert_hf.py --model HuggingFaceTB/SmolLM2-135M
echo '{ "url": "/weights/smollm2-135m" }' > checkpoint.json

# Start the signaling server and Caddy on http://localhost:8001
export CHAT_PASS_HASH="$(caddy hash-password --plaintext <password>)"
PORT=8081 node signal-server.js &
caddy run --config Caddyfile.dev
```

Open `http://localhost:8001/chat?direct=1` in two or more tabs to form a local cluster on a single machine. For LAN or domain deployments, TURN setup, and weight hosting, see [docs/deploying.md](docs/deploying.md).

### Tests

```bash
npm test            # Node test suites (no GPU required)
npm run test:gpu    # End-to-end peers in headless Chrome (requires GPU)
```

## Documentation

| Document | Contents |
|---|---|
| [docs/deploying.md](docs/deploying.md) | Checkpoint conversion, LAN/domain deployment, TURN, weight hosting, troubleshooting |
| [docs/architecture.md](docs/architecture.md) | Layer placement, WebRTC links, routing, wire format, paged KV cache, speculation, failure recovery |
| [docs/model.md](docs/model.md) | Supported architectures, forward pass specification, WGSL kernels |
| [docs/deepseek-v41.md](docs/deepseek-v41.md) | DeepSeek-V4.1-Flash architecture spec, conversion, MXFP4/FP8 layout, Engram, DSpark |
| [docs/development.md](docs/development.md) | URL parameters, dev pages, test suites, repository layout |
| [cli/README.md](cli/README.md) | CLI flags, headless GPU lending, terminal dashboard, agent integrations, self-hosting |

## References

- Borzunov et al., [Petals: Collaborative Inference and Fine-tuning of Large Models](https://arxiv.org/abs/2209.01188) (2022). Layer-split inference across volunteer machines.
- Leviathan et al., [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2023). Drafting and verifying multiple tokens per pass.
- Gloeckle et al., [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737) (2024). Multi-token prediction draft head.
- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (2023). Paged KV cache for concurrent sessions.
- Yang et al., [Gated Delta Networks](https://arxiv.org/abs/2412.06464) (2024). Linear-attention layers in Qwen3.8.

## Contributing

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). For larger changes, open an issue first and run `npm test` before opening a pull request. Contributions require agreeing to the [Contributor License Agreement](CLA.md) via the PR template checkbox.

## License

GNU Affero General Public License v3.0. See [LICENSE](LICENSE). Under [NOTICE](NOTICE), deployments must retain visible attribution to ClusterChat in the interface.

The demo privacy notice and terms (`site/privacy.html`, `site/terms.html`) apply only to the hosted demo; replace them when self-hosting.
