# Where the code in this repository comes from

This lists the origin and licence of everything this repository adds to official llama.cpp, and the licence points worth knowing before you share a build. It records what the licence files say (checked Dec 23, 2026); it is not legal advice.

## Code

| Source | Commit | Licence | What is used |
|---|---|---|---|
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | `557d166` | MIT, (c) 2023-2026 The ggml authors | The base, including its Qwen4 support |
| [ggml-org/llama.cpp #32159](https://github.com/ggml-org/llama.cpp/pull/32159) (Cary Palmer) | `4e3b93a` | MIT | A later fix for one-token expert products, as its own commit with its original author |
| [SILVERTHRONE32/llama.cpp-rdna3-int4](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4) (Sachin Mahesh) | `5e851d6` | MIT | RDNA3 kernels: chunked gated-delta-net prefill, prompt attention, INT4 (the INT4 part is not used by Qwen4) |
| [22Caught/llama.cpp-rdna3-int4](https://github.com/22Caught/llama.cpp-rdna3-int4/tree/qwen38-port), branch `qwen38-port` | `ea96735` | MIT | The port of those kernels that this repository builds on |
| [stbraune/llama.cpp-qwen4-gfx1100](https://github.com/stbraune/llama.cpp-qwen4-gfx1100) | `06695db` | MIT | The Qwen4 changes in the table below. His repository could not be reached on Dec 23, 2026; the copy used here was taken on Dec 16 and carries the MIT licence |

Each change taken from stbraune's fork is its own commit with its original author, and names the commit it came from:

| Original commit | Change |
|---|---|
| `41f4406`, `f017d5d` | Matrix-vector products tuned for RDNA3 |
| `baa236f`, `aa4b9ec` | Sparse attention on RDNA |
| `b85fff8` | Converters that read only the selected rows of a quantized cache |
| `0546b56` | Fused hyper-connection and shared-expert steps |
| `cacd617`, `9911454` | Faster top-k for the attention indexer |
| `9f874be` | Server: keep the cached conversation that is about to be used |
| `b64d9a0`, `b33e55d` | Tests for the above |

No code was taken from Avalon, Strata, rdna-boosts or rdna3-qwen4-opt. The last one has no licence file, so nothing in it may be reused without asking its author.

Much of the code from both forks, and this port, was written with AI assistance (Claude), as their authors state. How copyright applies to AI-written code is unsettled and differs by country.

Libraries that official llama.cpp bundles keep their own permissive licences (MIT, Apache 2.0, BSD or public domain). Their texts are in `licenses/` and `vendor/`, and stay in place here.

## One part that is not permissive: the web chat page

llama.cpp's built-in chat page uses the npm package `@ggml-org/llama-brand` (logos, colours, fonts), licensed `CC-BY-NC-4.0 AND MIT AND OFL-1.1`. The **NC part forbids commercial use**. The package is not in this repository, but a default build downloads a ready-made chat page built with it and puts it inside `llama-server`.

The [setup guide](docs/rdna3-qwen4/SETUP.md) therefore builds with `-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF`. The server then has no web page but keeps its whole API, which any chat app can use. This repository also changes llama.cpp's build script so that these flags drop a page downloaded by an earlier build in the same folder; without that change, the old page stays in. This applies to any recent llama.cpp build, not only this one.

The source of that page is here unchanged, in `ui/`, which llama.cpp marks as MIT. Its test pages include a few pictures of the Llama icon and of other companies' logos (`ui/apps/chat/tests/stories/`, `ui/lib/`). The recommended build uses none of them. Logos can also be trademarks, which a code licence does not cover.

## Models

Not included here; download them yourself.

| Model | Licence |
|---|---|
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Apache 2.0 |
| [ISTA-DASLab GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [unsloth GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [ggml-org GGUFs](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | Apache 2.0 |
| Qwen3.8-Flash-Next (a different model) | Qwen Community License 1.0, **not** Apache |

## If you share a build or a copy

Keep `LICENSE`, `licenses/`, the licence files under `vendor/`, and this file. If you share the model files too, include the model's Apache 2.0 licence and say that the files are quantized, that is, changed.
