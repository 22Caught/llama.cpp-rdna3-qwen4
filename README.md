# Qwen4-35B-A3B on the AMD RX 7900 XT

This is a recent [llama.cpp](https://github.com/ggml-org/llama.cpp) with a small set of speed changes for running ordinary **Qwen4-35B-A3B** GGUF files on an AMD RDNA3 card (gfx1100), aimed at reading long documents and books on one 20 GB RX 7900 XT.

> **Status: experimental and not yet run on a GPU.** It was prepared on a machine without one, so its speed and its output on real hardware are unknown. Run `examples/rdna3-qwen4/selftest.sh` before you trust anything it writes.

- [Setup and comparison guide](docs/rdna3-qwen4/SETUP.md): build, check, serve, and compare with other engines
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
