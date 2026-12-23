# Qwen4-35B-A3B on an RX 7900 XT: setup and comparison guide

Last updated Dec 23, 2026. Origins and licences are in [THIRD_PARTY.md](../../THIRD_PARTY.md).

> **Status: experimental, never run on a GPU.** It was prepared on a machine without one. Run the self-test in step 2 before you trust its output or its speed.

## What this is

llama.cpp of Dec 23, 2026 (`24cb049`) plus what it still lacks for Qwen4 on RDNA3. Ordinary Qwen4 GGUF files work; there is no special model file to prepare.

| Part | Effect on Qwen4 |
|---|---|
| Chunked prompt kernel for the gated delta net layers | Faster prompt reading in 30 of the 40 layers |
| Sparse attention while writing with a Q8 cache | Qwen4's attention layers pick about 2,000 positions out of the whole context. With a Q8 cache, llama.cpp reads all of it for every word it writes. This build reads only the picked ones, from about 8,200 tokens of context |
| Faster top-k, tuned matrix products, two fused steps | Less time per token |

Everything else, including sparse attention for prompts, is llama.cpp's own.

**Not measured:** any speed. stbraune measured 63-68 tokens/s at 100k-200k context on his 7900 XT with his own fork, before llama.cpp had sparse attention for this card. Step 5 shows what is left of that gain on yours.

## Step 1: Build

You need Linux and a recent ROCm. The code was compile-checked against the headers of ROCm 6.4.3.

```bash
git clone https://github.com/22Caught/llama.cpp-rdna3-qwen4 && cd llama.cpp-rdna3-qwen4
export ROCM_PATH=/opt/rocm
cmake -S . -B build-qwen4 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DGGML_CUDA_FA_QUANTS=q8_0-q8_0 \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-qwen4 --target llama-server llama-bench llama-perplexity test-backend-ops -j 8
```

The last two flags leave out the web chat page, which contains non-commercial material ([details](../../THIRD_PARTY.md)). The API is complete without it. They also work in a build folder that was first built with the page; llama.cpp's own script would have kept the old page. `-DGGML_CUDA_FA_QUANTS=q8_0-q8_0` builds the attention kernels for a Q8 cache only (F16 is always included), which shortens the build.

If you built an earlier version of this repository, use a new build folder.

## Step 2: Check the kernels on your GPU

```bash
examples/rdna3-qwen4/selftest.sh build-qwen4
```

This compares every changed kernel with the CPU. All lines must say PASS. If one fails, stop: the output of that build cannot be trusted.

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

The defaults are 64k context, a Q8 cache, and speculative decoding off. Every setting is listed at the top of `serve.sh`; `serve.sh --print` shows the command without running it. Use the cache types `q8_0` or `f16`; other types work but read the whole context for every word. If the server runs out of memory, lower `QWEN4_CTX` or `QWEN4_UB`, or set `QWEN4_NCMOE=8` to keep the experts of 8 layers in system RAM.

**Optional: keep long books ready.** Reading a book takes far longer than answering a question about it. With a folder in `QWEN4_DISK`, llama.cpp saves conversations there when they no longer fit in RAM and when the server stops, and loads them back instead of reading the text again, also after a restart. llama.cpp calls this experimental. Expect roughly 0.8 GB per conversation at a full 64k context, and clear the folder yourself: there is no size limit unless you add `--cache-disk-max-size` (in MiB).

```bash
QWEN4_DISK=~/qwen4-conversations examples/rdna3-qwen4/serve.sh
```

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
| Your Qwen3.8-27B INT4 | Start it from its own build, [llama.cpp-rdna3-int4](https://github.com/22Caught/llama.cpp-rdna3-int4). Different model: compare quoting as well as speed |
| This build without one change | Start `serve.sh` with `GGML_GDN_CHUNK=0` (prompt kernel off) or `GGML_FA_SPARSE_Q8=0` (sparse attention while writing with a Q8 cache off) |

Test one size well above 8,000 tokens: sparse attention only takes over from about that point. Use only one of the two switches at a time, so you can see what each change is worth.

## If your languages drift

Qwen4 is reported to slip Chinese or English words into other languages. There is an Apache 2.0 [fix](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) that loads with `serve.sh --lora qwen4-35b-a3b-multilingual-fix.gguf`. It works by holding back other scripts, and its language list does not mention ancient languages, so run `compare.py` with and without it on your own texts.

## What was checked

All of this was done on Dec 23, 2026 on a machine without a GPU.

- **Same results as llama.cpp.** On the CPU, a small synthetic Qwen4 model gives bit-identical output with this build and with the unchanged llama.cpp it is based on (582 tokens, flash attention on and off). This covers the change to the model's graph, not the GPU kernels.
- **GPU code.** Every changed GPU file compiles for RDNA3 (gfx1100) with clang 18 and AMD's public ROCm 6.4.3 headers, and a planted mistake was caught. The kernels added here fit in the card's registers.
- **Sparse attention with a Q8 cache.** The rule was applied to the attention inputs of a running model: it recognises Qwen4's cache layout, and it agrees with the code that converts only the picked rows.
- **Tests.** The server, tools and tests build without warnings. The operator tests for each change run on the CPU, including attention, top-k and gated delta net cases with Qwen4's shapes.
- **Launcher.** By default nothing is drafted, also with leftover settings in the shell. With drafting on, the text is the same. With `QWEN4_DISK`, a restarted server reused 1,498 of 1,502 tokens and gave the same answer.
- **Web page.** With the two build flags, a page left in the build folder by an earlier build is not included.
- **`compare.py`** was tested with a real server and a tiny model, a text that switches between English and Greek, a context that is too small, and a server that is gone. `selftest.sh` reports a failure when there is no GPU.

**Not checked:** anything on a GPU. Correct results, speed, memory use, and whether each change applies to the real model are for steps 2 and 5 to show.
