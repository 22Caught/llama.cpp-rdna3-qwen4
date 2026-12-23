# Qwen4-35B-A3B on an RX 7900 XT: setup and comparison guide

Last updated Dec 23, 2026. Origins and licences are in [THIRD_PARTY.md](../../THIRD_PARTY.md).

> **Status: experimental, never run on a GPU.** It was prepared on a machine without one. Run the self-test in step 2 before you trust its output or its speed.

## What this is

The [`qwen38-port`](https://github.com/22Caught/llama.cpp-rdna3-int4/tree/qwen38-port) INT4 port (llama.cpp `557d166`, Dec 15, 2026, with the RDNA3 kernels) plus the changes from stbraune's Qwen4 fork that this llama.cpp does not have yet. Ordinary Qwen4 GGUF files work; there is no special model file to prepare.

| Part | Effect on Qwen4 |
|---|---|
| Sparse attention on RDNA | Qwen4's attention layers pick about 2,000 cells out of the whole context. In llama.cpp `557d166`, RDNA3 reads all of it, and speed falls as the context grows |
| Selected-row conversion for Q4/Q5 caches | Keeps a Q4 cache from being converted in full for every token (llama.cpp already does this for Q8) |
| Faster top-k, fused hyper-connection steps, matrix-vector tuning | Less time per token |
| Chunked gated-delta-net prefill (from the original fork) | Faster prompt reading in 30 of the 40 layers |
| Server prompt cache fix | The conversation you return to is not thrown out |

**New in this port:** the original fork's attention kernel used to claim these layers first and read the whole context. It now steps aside wherever the sparse kernel applies. `GGML_FA_RDNA3_SPARSE=0` brings the old behaviour back, and a number sets the context size from which the sparse kernel takes over (see `tune.sh` in step 2).

**The INT4 kernels do not help here.** They cannot run the experts, which hold about 93% of Qwen4's weights. They stay off for ordinary GGUF files.

**Left out of stbraune's fork:** the two MTP fixes and the row conversion for Q8 (already in llama.cpp), the ADD-SOFTPLUS-MUL fusion (llama.cpp's own gated-delta-net fusion covers it when writing), and the opt-in switches and profiling he measured as neutral or left off.

**Not measured:** any speed. stbraune measured 63-68 tokens/s at 100k-200k context on his 7900 XT, 38-70% above official llama.cpp of Dec 6, with most experts in system RAM. llama.cpp has improved since, so expect a smaller gap over today's version: on Dec 18, 2026 it gained its own sparse attention for RDNA3 ([#32741](https://github.com/ggml-org/llama.cpp/pull/32741)). As of Dec 23 it uses it to read prompts, and to write with an F16 cache, but not to write with a Q8 cache.

## Step 1: Build

You need Linux and a ROCm release whose clang is LLVM 19 or newer, the same as for the 27B INT4 port.

```bash
git clone https://github.com/22Caught/llama.cpp-rdna3-qwen4 && cd llama.cpp-rdna3-qwen4
export ROCM_PATH=/opt/rocm
cmake -S . -B build-qwen4 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DGGML_NATIVE=ON \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON \
  "-DGGML_CUDA_FA_QUANTS=q8_0-q8_0;q8_0-q4_0" \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-qwen4 --target llama-server llama-bench llama-perplexity test-backend-ops -j 8
```

The last two flags leave out the web chat page, which contains non-commercial material ([details](../../THIRD_PARTY.md)). The API is complete without it. They also work in a build folder that was first built with the page; llama.cpp's own script would have kept the old page. `q8_0-q4_0` is only needed for a Q4 value cache.

## Step 2: Check the kernels on your GPU

```bash
examples/rdna3-qwen4/selftest.sh build-qwen4
```

This compares every changed kernel with the CPU. All lines must say PASS. If one fails, stop: the output of that build cannot be trusted.

**Then find your card's best setting for long prompts** (a few minutes):

```bash
examples/rdna3-qwen4/tune.sh build-qwen4
```

From about 16,000 tokens, prompts can be read by the sparse kernel or by the RDNA3 dense one. The switch point in the code was chosen against llama.cpp's own dense kernel, which may be slower than the one here. `tune.sh` times both on your card and prints the setting to use, if any.

## Step 3: Get a model

A good starting point for 20 GB is ISTA's Q3_K: about 15.1 GB on the GPU, and its makers measured no meaningful quality difference from their larger builds. The n-gram table stays on the SSD.

```bash
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --include "*Q3_K-00001-of-00002.gguf" "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" --local-dir qwen4
```

That is about 38 GB. The table at full precision (`ngram-BF16`, 41 GB instead of 22 GB) is what its makers recommend if you have the space.

## Step 4: Serve

```bash
export QWEN4_BIN="$PWD/build-qwen4/bin"
export QWEN4_MODEL="$PWD/qwen4/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf"
export QWEN4_PLE="$PWD/qwen4/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
examples/rdna3-qwen4/serve.sh
```

The defaults are 64k context, a Q8 cache, and speculative decoding off. Every setting is listed at the top of `serve.sh`; `serve.sh --print` shows the command without running it. If the server runs out of memory, lower `QWEN4_CTX` or `QWEN4_UB`, or set `QWEN4_NCMOE=8` to keep the experts of 8 layers in system RAM.

**Optional: speculative decoding.** It is off by default. `QWEN4_MTP=on` makes the model guess two tokens ahead with its own MTP head and check them in one pass; the full model still decides every token. The ISTA files contain the head. For files without one, such as ggml-org's, also set `QWEN4_DRAFT` to the separate `mtp-...gguf`.

```bash
QWEN4_MTP=on examples/rdna3-qwen4/serve.sh
```

On the RX 7900 XT, users of other engines report gains that depend on the text: larger for code and repetitive text, smaller for prose. It takes some extra VRAM, and reading prompts gets somewhat slower. Try both with `compare.py`.

## Step 5: Compare

`compare.py` sends the same prompts to each server and times them itself. It also asks for passages of your own text to be copied word for word, which shows how well each option quotes. Use your real documents, long enough for the largest size you test.

```bash
# with this build's server running:
examples/rdna3-qwen4/compare.py run --name rdna3-qwen4 --text doc1.txt doc2.txt --note "ISTA Q3_K, Q8 cache, no drafting"
# stop it, start the next one, and repeat with another --name (and --url if its port differs)
examples/rdna3-qwen4/compare.py table
```

`compare.py` measures how many tokens your text really holds, so the sizes are close to what you ask for even when the script changes along the way. If a server refuses a size or stops, the sizes finished before it are kept.

**Keep it fair.** Run one server at a time, with the same model file, context size and cache type, and speculative decoding off in all of them or on in all of them (Avalon and Strata turn it on themselves). Where an engine needs its own file, as Strata does, say so in `--note`.

| Compare with | How |
|---|---|
| Official llama.cpp, today's version | The most important comparison. Build it with the same flags, then use `serve.sh` with `QWEN4_BIN` pointing at it. Run it with the Q8 cache and once more with `QWEN4_KV=f16`, which lets it use sparse attention while writing (about 0.6 GB more at 64k context) |
| stbraune's fork | Same, with `QWEN4_BIN`. Its repository could not be reached on Dec 23, 2026 |
| Avalon | Use its own installer and settings, then `compare.py` with its `--url`. It moves experts between RAM and VRAM by itself |
| Your Qwen3.8-27B INT4 | Start it with `examples/rdna3-int4/serve.sh`. Different model: compare quoting as well as speed |
| This build without one change | Start `serve.sh` with `GGML_FA_RDNA3_SPARSE=0` (attention) or `GGML_GDN_CHUNK=0` (gated delta net) |

Test one size well above 16,000 tokens: sparse attention only takes over for prompts from about that point.

## Using Qwen3.8-27B INT4 from the same build

The same build runs both models, one at a time: each needs about 15 GB. Follow [the 27B guide](../rdna3-int4/SETUP.md) with `INT4_BIN="$PWD/build-qwen4/bin"`.

- Each file gets its own path. The loader marks the weights of a rotated INT4 file, so the INT4 kernels never touch another model, not even a draft model loaded beside it.
- The sparse attention and the new fused steps do not occur in the 27B.
- Speculative decoding is off by default for the 27B too; `INT4_MTP` turns it on, as the 27B guide explains.

## If your languages drift

Qwen4 is reported to slip Chinese or English words into other languages. There is an Apache 2.0 [fix](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) that loads with `serve.sh --lora qwen4-35b-a3b-multilingual-fix.gguf`. It works by holding back other scripts, and its language list does not mention ancient languages, so run `compare.py` with and without it on your own texts.

## What was checked

- Every changed GPU file compiles to RDNA3 (gfx1100) machine code with clang 18 and AMD's public ROCm 6.4.3 headers. A planted mistake was caught. `int4-wmma.cu` needs a newer clang, so it was only type-checked, with stand-ins for three newer built-ins.
- The server, tools and tests build and link on the CPU. The Qwen4 graph change gives bit-identical output to the original on a small synthetic Qwen4 model (582 tokens, prompt and token by token). The new operator tests run on the CPU.
- Both models' operation order was listed: the new fused steps match Qwen4's and do not occur in the 27B's. Rotated-file marking was checked in both load orders. Both launchers were run on the CPU with tiny random models: by default nothing is drafted, and with drafting turned on the text is the same.
- A build folder that already held the web chat page was rebuilt with the two flags: the page is gone and the API still answers.
- `serve.sh` and `compare.py` were run against a real llama-server with a tiny random model, and `compare.py` against a simulated server of known speed. The self-test reports a failure when there is no GPU.
- On Dec 23: the official fix for one-token expert products was added with its tests, which pass on the CPU, and the changed file passes the compile check for gfx1100. `compare.py` was tested with a text that switches between English and Greek, a context that is too small, and a server that is gone.
- Not checked: anything on a GPU. Correct results, speed, memory use, and whether each fusion applies to the real model are for steps 2 and 5 to show.
