# Qwen4-35B-A3B on the AMD RX 7900 XT

This is a recent [llama.cpp](https://github.com/ggml-org/llama.cpp) with a small set of speed changes for running ordinary **Qwen4-35B-A3B** GGUF files on an AMD RDNA3 card (gfx1100), aimed at reading long documents and books on one 20 GB RX 7900 XT.

> **Status: experimental and not yet run on a GPU.** It was prepared on a machine without one, so its speed and its output on real hardware are unknown. Run `examples/rdna3-qwen4/selftest.sh` before you trust anything it writes.

- [Setup and comparison guide](docs/rdna3-qwen4/SETUP.md): build, check, serve, and compare with other engines
- [What was taken out, and when](#what-was-taken-out-and-when): parts dropped because llama.cpp now has them
- [THIRD_PARTY.md](THIRD_PARTY.md): where every part comes from, and its licence

## What it adds to llama.cpp

The base is llama.cpp [`24cb049`](https://github.com/ggml-org/llama.cpp/commit/24cb0499694fbd7ebcbb48fc1e3e45ed79ee273b) (Dec 23, 2026). It already has Qwen4 support and sparse attention for RDNA3, so only what it still lacks on this card is added:

| Change | What it is for | From |
|---|---|---|
| Prompt kernel for the gated delta net layers | Reads prompts in chunks of 64 tokens in 30 of the 40 layers. llama.cpp's own version of this does not run on the RX 7900 series, which takes the tokens one by one | Sachin Mahesh |
| Sparse attention while writing with a Q8 cache | llama.cpp uses it to read prompts, and to write with an F16 cache. With a Q8 cache it reads the whole context for every word it writes | stbraune's rule, rewritten here |
| Faster top-k | Picks the positions that sparse attention reads, in one GPU job per batch instead of several | stbraune |
| Matrix products tuned for RDNA3 | Less time per token, mostly for the small matrices of the hyper-connections | stbraune |
| Two fused steps | Fewer separate GPU jobs per layer. Probably a small gain | stbraune |
| Launcher, GPU self-test, comparison script | Setting up, checking and measuring | this repository |

None of these has been measured in this combination. `compare.py` compares it with official llama.cpp on your own documents; if you see no clear gain there, use official llama.cpp, which is tested by far more people.

## Where this comes from

| Date | What happened |
|---|---|
| **Nov 1, 2026** | **Original INT4 repository created**: [SILVERTHRONE32/llama.cpp-rdna3-int4](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4), by Sachin Mahesh, built on llama.cpp of Aug 3 |
| **Dec 3, 2026** | **Forward-port fork created**: [22Caught/llama.cpp-rdna3-int4](https://github.com/22Caught/llama.cpp-rdna3-int4/tree/qwen38-port), which moves his work to a newer llama.cpp. This repository is based on it |
| Dec 4, 2026 | First Qwen4 commits in [stbraune's fork](https://github.com/stbraune/llama.cpp-qwen4-gfx1100). Its creation date is not known here, because it could not be reached when this was written |
| Dec 16, 2026 | This repository created, combining the two |
| Dec 23, 2026 | Cut down to Qwen4 only, on llama.cpp of Dec 23 |

## What was taken out, and when

This patch shrinks as llama.cpp adds the same things itself. Dates in the right column are when the change was merged into llama.cpp.

### December 23, 2026: moved to llama.cpp of Dec 23 (`24cb049`)

| Taken out | In this patch since | What llama.cpp has now |
|---|---|---|
| Sparse attention for RDNA3 (stbraune) | Dec 16 | Its own version, since Dec 18 ([#32741](https://github.com/ggml-org/llama.cpp/pull/32741)). One case stays in the patch: writing with a Q8 cache |
| The setting for when sparse attention starts, and `tune.sh`, the script that measured it | Dec 16 | The same change makes this choice itself |
| Server fix that keeps the conversation you are about to return to (stbraune) | Dec 16 | A different answer to the same problem, since Dec 16 ([#32303](https://github.com/ggml-org/llama.cpp/pull/32303)): conversations dropped from memory can be saved to disk. It is experimental and off by default; `QWEN4_DISK` turns it on |
| Fix for one expert's results overwriting the next one's (Cary Palmer) | Dec 23 | It came from llama.cpp, merged there on Dec 16 ([#32159](https://github.com/ggml-org/llama.cpp/pull/32159)). It was copied here by itself first, and is now part of the base |

### December 16, 2026: first Qwen4 version

| Left out from the start | What llama.cpp had |
|---|---|
| Converting only the selected positions of a Q8 cache (stbraune) | The same thing, since Dec 7 ([#33682](https://github.com/ggml-org/llama.cpp/pull/33682)) |

### December 15, 2026: moved to llama.cpp of Dec 15 (`557d166`)

This was before the Qwen4 version existed, in [llama.cpp-rdna3-int4](https://github.com/22Caught/llama.cpp-rdna3-int4/tree/qwen38-port), which this patch grew out of. All of these parts came from Sachin Mahesh's fork.

| Taken out | What llama.cpp had |
|---|---|
| Attention norm, position encoding and cache write in one step | The same, since Aug 9 ([#26767](https://github.com/ggml-org/llama.cpp/pull/26767)), and for Qwen's kind of position encoding since Nov 24 ([#32500](https://github.com/ggml-org/llama.cpp/pull/32500)) |
| Convolution steps of the gated delta net layers in one step | The same, since Dec 8 ([#33868](https://github.com/ggml-org/llama.cpp/pull/33868)) |
| Kernel for writing with the gated delta net layers, with its norm and gate steps built in | The same, since Dec 8 ([#33868](https://github.com/ggml-org/llama.cpp/pull/33868)) |
| Sending the inputs to the card together | Its own version, since Nov 25 ([#30685](https://github.com/ggml-org/llama.cpp/pull/30685)) |
| Matrix product and the addition after it in one step, when writing | Already in the version the original fork is built on (Aug 3) |
| Extra tests for the gated delta net layers | Tests of the same kind, since Oct 14 ([#29353](https://github.com/ggml-org/llama.cpp/pull/29353)) |

### Taken out for other reasons

On December 23 the Qwen3.8-27B INT4 code moved to its own repository (see below), and the converters for Q4 and Q5 caches were dropped because the launcher uses Q8. These two, not llama.cpp, account for most of the drop in size, from about 5,200 added lines of code, scripts and tests to about 1,200.

The next part likely to go is the prompt kernel for the gated delta net layers. llama.cpp has its own ([#29353](https://github.com/ggml-org/llama.cpp/pull/29353)), and once that runs on the RX 7900 series, this patch loses its main reason to exist.

## Quick start

You need Linux, a recent ROCm, an RDNA3 card that builds as gfx1100, and about 40 GB of disk for the model.

```bash
git clone https://github.com/22Caught/llama.cpp-rdna3-qwen4 && cd llama.cpp-rdna3-qwen4
# then follow docs/rdna3-qwen4/SETUP.md:
#   step 1  build
#   step 2  examples/rdna3-qwen4/selftest.sh build-qwen4    every line must say PASS
#   step 3  download a model
#   step 4  examples/rdna3-qwen4/serve.sh
```

Speculative decoding is available and off by default. The build leaves out llama.cpp's web chat page, because it contains non-commercial logo material; the server's API is complete, so any chat app that speaks the OpenAI API can use it.

## Credit

- **[Sachin Mahesh](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4)** (SILVERTHRONE32): the prompt kernel for the gated delta net layers.
- **[stbraune](https://github.com/stbraune/llama.cpp-qwen4-gfx1100)** (commits by z3pr4h): top-k, matrix products, the fused steps, and the idea and measured switch point for sparse attention with a quantized cache. His commits are here under the original author's name.
- **[The ggml authors](https://github.com/ggml-org/llama.cpp)**: llama.cpp itself, including its Qwen4 support and sparse attention.

This repository is not affiliated with or endorsed by any of them. Please report problems [here](https://github.com/22Caught/llama.cpp-rdna3-qwen4/issues), not to them.

## What happened to Qwen3.8-27B INT4?

Earlier versions of this repository also ran the rotated INT4 file of Qwen3.8-27B. That code lives in its own repository, [llama.cpp-rdna3-int4](https://github.com/22Caught/llama.cpp-rdna3-int4). **This build cannot run that file correctly:** its weights are stored rotated, and official llama.cpp does not know how to read them. The last version here that ran both is commit [`d2a995f`](https://github.com/22Caught/llama.cpp-rdna3-qwen4/tree/d2a995fcee70fa6d633d95131760a713b4d4c2be).

## How this was made

This port was made with **AI assistance**. Claude (Anthropic's AI model) merged the changes, wrote the connecting code, scripts and guides, and tested them as described in the [guide](docs/rdna3-qwen4/SETUP.md#what-was-checked). The repository owner ([22Caught](https://github.com/22Caught)) directed the work. The code has not been reviewed line by line by an experienced human GPU developer. For that reason it will not be submitted to llama.cpp, and please don't submit it there on this project's behalf.

llama.cpp is included as an unchanged snapshot, followed by one commit per change. Its own history is in [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).

## Licence

MIT, see [LICENSE](LICENSE). llama.cpp is Copyright (c) 2023-2026 The ggml authors, and both forks are under the same licence. Libraries bundled with llama.cpp keep their own permissive licences. [THIRD_PARTY.md](THIRD_PARTY.md) has the full list, including the one part of llama.cpp to watch, its web chat page. No model weights are included; Qwen4-35B-A3B is released by the Qwen team under Apache 2.0.

For everything else about llama.cpp, see [its own README](https://github.com/ggml-org/llama.cpp/blob/24cb0499694fbd7ebcbb48fc1e3e45ed79ee273b/README.md).
