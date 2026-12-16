# RDNA3 INT4 Qwen3.8-27B Setup Guide

Last updated Dec 15, 2026. Part of the `qwen38-port` branch of [22Caught/llama.cpp-rdna3-int4](https://github.com/22Caught/llama.cpp-rdna3-int4/tree/qwen38-port).

> **You are reading the copy in llama.cpp-rdna3-qwen4.** Its build runs the 27B too, so here you can skip the clone in step 1 and the build in step 2: use this repository and read `build-rdna3` as `build-qwen4`, and set `INT4_BIN="$PWD/build-qwen4/bin"`. Run the preflight check as `preflight.sh --build build-qwen4`. "This branch" below means `qwen38-port`, and the patch file beside this guide recreates that branch, not this repository.

## What you get

The `qwen38-port` branch brings the SILVERTHRONE32 RDNA3 INT4 speed path onto llama.cpp master as of commit `557d166` (Dec 15, 2026): it is that commit's source with the port applied, 28 files changed (about 4,300 added lines, including the check scripts and calibration tools). The same change is also included as a single patch, [`rdna3-int4-qwen27b.patch`](rdna3-int4-qwen27b.patch), next to this guide.

It contains the INT4 WMMA kernels, the RDNA3 gated-delta-net prefill and flash-attention kernels, the decode fusions upstream lacks, the IQ4_XS head cache, the launch scripts and the quantization tools, plus Q8 cache support and optional multilingual calibration added in the port. Upstream llama.cpp now does several of the fork's other speedups itself, so those are left to upstream; the table at the end lists them. It leaves out the fork's Ossicle audio changes.

Realistic target on one RX 7900 XT: about 45-48 tokens/s decode and about 1,900-2,000 tokens/s prefill (pp512, fast preset) on Qwen3.8-27B. The fork logged 47.9-49.3 tokens/s decode; its 50.1 headline was a peak. This version leaves out five small decode fusions that upstream has no equivalent for, an estimated 3-4% of decode speed.

**What was tested here, and what was not.** The port was prepared in a workspace with no AMD GPU and no ROCm, so nothing ran on a GPU:

- Every changed GPU file type-checks for gfx1100 with clang 18, host and device side, using stand-in ROCm headers. A deliberate mistake planted in each new piece of code was caught, so the check really compiles it.
- The whole tree built and linked in a CPU build, including the model loader, server, benchmark, perplexity tool and backend tests; the loader recognizes a rotated INT4 file. The head-cache tool built against the new ggml.
- The patch applies cleanly to a fresh checkout of `557d166`; this branch is the result, plus its README, this guide and a few CI workflow changes. The quantization tools work with the newer gguf-py, and the GPTQ math tests and both check scripts pass with stand-in tools.
- Not tested: actual speed, correctness of output, and whether every fusion fires on the real graph. Step 5 is how you check those; `verify.sh --switches` times each remaining speedup on its own.

## Requirements

You need Linux with a recent ROCm, about 140 GB of free disk, and a few hours for the one-time model preparation.

| Item | Needed | Why |
|---|---|---|
| GPU | RX 7900 XT (gfx1100) | The kernels target RDNA3 only |
| OS | Linux | The scripts and head tool use POSIX calls |
| ROCm | A release whose clang supports `__amdgpu_buffer_rsrc_t` (LLVM 19 or newer) | The INT4 kernels use raw-buffer load builtins; clang 18 rejects them |
| Disk | about 140 GB free | HF download 55 GB, BF16 GGUF 55 GB, INT4 GGUF 16 GB, head cache 0.7 GB |
| RAM | 32 GB or more (the long calibration keeps about 10 GiB of samples in RAM) | The GGUF readers memory-map large files |
| Python | 3.10+ with ROCm PyTorch, `transformers` (with Qwen3.5 support), `numpy`, `scipy`, `safetensors`, `sentencepiece` | GPTQ calibration runs on the GPU through PyTorch |
| Data | WikiText-2 raw (`wiki.train.raw`, `wiki.test.raw`); plain text in your languages only for the optional multilingual calibration | Calibration text for GPTQ; wiki.test.raw for the quality check |

The fork's author built with ROCm "10.1" and AMD clang 24. If your build fails on `__amdgpu_buffer_rsrc_t` or `__builtin_amdgcn_raw_buffer_load_b128`, your compiler is too old: upgrade ROCm.

## Step 1: Get the source

Clone this branch; it is ready to build.

```bash
git clone -b qwen38-port https://github.com/22Caught/llama.cpp-rdna3-int4 llama.cpp-int4
cd llama.cpp-int4
```

To start from official llama.cpp instead, check out commit `557d166` and run `git apply rdna3-int4-qwen27b.patch` with the patch from this folder; the result is the same source. Moving to a newer llama.cpp later needs the port redone; it will not apply blindly.

**Check your machine.** Run the preflight check from the `llama.cpp-int4` folder. It changes nothing: it checks the GPU, the ROCm compiler, RAM, disk space, the Python packages and any files you already made, says how to fix each problem, and tells you which step is next. Run it again any time to see your progress; it saves its results to `preflight-report.txt`.

```bash
examples/rdna3-int4/preflight.sh
```

## Step 2: Build for gfx1100

These are the fork's measured build flags. Point `ROCM_PATH` at your ROCm install (often `/opt/rocm`).

```bash
export ROCM_PATH=/opt/rocm
cmake -S . -B build-rdna3 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DGGML_NATIVE=ON \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON \
  -DGGML_CUDA_FA_QUANTS=q8_0-q8_0 \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-rdna3 --target llama-bench llama-perplexity llama-server test-backend-ops -j 8
```

`-DGGML_CUDA_FA_QUANTS=q8_0-q8_0` limits the attention kernels to the two cache types this setup uses, F16 (always built) and Q8, which shortens the build. Current llama.cpp includes Q8 by default; just don't leave it out, or every generated token would first convert the whole cache to F16, which is crippling at long context.

The last two flags leave out llama.cpp's built-in web chat page. A ready-made copy is otherwise downloaded into the server, and it uses a logo package (`@ggml-org/llama-brand`) whose licence includes CC-BY-NC, which forbids commercial use. The server's API is complete without the page. This also works in a build folder that was first built with the page.

Then run the GPU kernel self-test. It compares the GPU against the CPU for each operation, including upstream's long-prompt gated-delta-net cases, which run the fork's chunked kernel:

```bash
build-rdna3/bin/test-backend-ops -o GATED_DELTA_NET
build-rdna3/bin/test-backend-ops -o FLASH_ATTN_EXT
```

Every line should say OK. A FAIL here means a kernel computes wrong results; stop and report it before going further.

## Step 3: Make the rotated INT4 model file

The speedup only works with a specially prepared GGUF: Hadamard-rotated weights, GPTQ-quantized to INT4, with an 8-bit or 6-bit output layer. Run everything from the patched `llama.cpp-int4` folder. Expect several hours in total.

1. Install the Python tools.

   ```bash
   pip install -r requirements.txt scipy safetensors huggingface_hub
   pip install -U transformers   # needs a release that includes the qwen3_5 model
   # PyTorch for ROCm: follow pytorch.org's ROCm install line for your ROCm version
   ```

2. Choose the calibration text. GPTQ tunes the 4-bit weights on sample text. The default is English WikiText, `wiki.train.raw`, as in the original fork: it suits English and general use, and its roughly 2 million tokens are enough for the long calibration in step 6. With English, go straight to step 3.

   **Optional: multilingual calibration.** If the model will read other languages, calibrating on English only leaves them less protected, so build a mixed file instead. Save plain text in each target language, one UTF-8 file per language or period (for Greek, one file each for Homeric, Classical, Koine, Byzantine and Modern), plus English `wiki.train.raw`. mix_calib.py normalizes everything to Unicode NFC and splits files that have no blank lines between paragraphs, so plain text dumps work as they are. Aim for 800,000 characters per file: the long calibration in step 6 needs over a million tokens in total, and the tool flags files that are short.

   If the work is translating into English, also give English and translation a bigger share. `make_pairs.py` turns parallel text into paragraphs of an original passage followed by its English translation, so calibration sees the same read-then-write-English pattern as your real use. For Greek, Latin and Hebrew, download the parquet file of the [sol-r/ancient-aligned](https://huggingface.co/datasets/sol-r/ancient-aligned) dataset on Hugging Face (about 70,000 passages and verses with English: Homer, Thucydides, Cicero, Ovid, the Septuagint, the Greek New Testament, the Hebrew Bible, the Vulgate), save it as `ancient-aligned.parquet`, and `pip install pyarrow` to read it; if a language name doesn't match, the tool lists the names the file uses. For Arabic, Persian, Turkish and the modern languages, export [Tatoeba](https://tatoeba.org/en/downloads) sentence pairs with English as TSV (add `--english-first` if English is the first language in your export). Two line-by-line matching files also work (`--src original.txt --tgt english.txt`). The command below gives English WikiText double weight; counting the English half of each pair, English is then about a fifth of the mix, and the tool prints each file's share. These datasets carry attribution licences (CC BY-SA, CC BY): fine for calibrating your own model; credit them if you ever publish the calibration file.

   ```bash
   # Optional: only for the multilingual calibration file
   pip install pyarrow
   for l in greek latin hebrew; do
     python tools/rdna3-int4-quant/make_pairs.py pairs_${l}_en.txt --table ancient-aligned.parquet --language $l
   done
   python tools/rdna3-int4-quant/make_pairs.py pairs_ar_en.txt --tsv tatoeba_ara_eng.tsv
   python tools/rdna3-int4-quant/mix_calib.py calib_mix.txt --chars 800000 --weight wiki.train.raw=2 \
     wiki.train.raw pairs_greek_en.txt pairs_latin_en.txt pairs_hebrew_en.txt pairs_ar_en.txt \
     ar.txt he.txt fa.txt tr.txt it.txt es.txt fr.txt \
     grc_homeric.txt grc_classical.txt grc_koine.txt grc_byzantine.txt el.txt
   ```

3. Download the model.

   ```bash
   huggingface-cli download Qwen/Qwen3.8-27B --local-dir qwen38-27b
   ```

4. Convert to BF16 GGUF. `GGUF_NO_SHARED_INPUT_MERGE=1` is required: it keeps `attn_qkv`/`attn_gate` and `ssm_beta`/`ssm_alpha` as separate tensors, which the tools and fusions expect.

   ```bash
   GGUF_NO_SHARED_INPUT_MERGE=1 python convert_hf_to_gguf.py qwen38-27b \
     --outtype bf16 --no-mtp --outfile qwen38-27b-bf16.gguf
   ```

5. Sanity-check the conversion before the long run. This pushes 4 sequences through all layers at full precision and prints a perplexity. Use English text here so the number is comparable: roughly 4-15 means the tools read the GGUF correctly; hundreds or more means a layout mismatch, so stop.

   ```bash
   python tools/rdna3-int4-quant/gptq_layerwise.py --gguf qwen38-27b-bf16.gguf \
     --hf qwen38-27b --calib-text wiki.train.raw --validate 4
   ```

6. Run GPTQ calibration, one layer at a time on the GPU, with the accuracy options. 512 sequences of 2,048 tokens show the compression how the model handles long documents, spread evenly across the calibration file. `--act-order` quantizes the most active weights first, and `--sequential` tunes each layer on the outputs of the already-compressed layers before it; both keep the file format unchanged. The samples (about 10 GiB) are kept in system RAM automatically, so you need 32 GB of RAM. Expect a run several times longer than the default recipe: plan for overnight. If the text is too short, the script stops and says how many tokens it needs. For the author's original recipe instead, drop the two new options and use `--calib 128 --ctx 512 --bs 8`.

   ```bash
   CALIB=wiki.train.raw   # or calib_mix.txt, if you built the multilingual file in step 2
   python tools/rdna3-int4-quant/gptq_layerwise.py --gguf qwen38-27b-bf16.gguf \
     --hf qwen38-27b --calib-text $CALIB --group 32 \
     --calib 512 --ctx 2048 --bs 4 --act-order --sequential \
     --out gptq27b_g32.safetensors
   ```

7. Write the rotated INT4 GGUF with an 8-bit output layer (`--embd q8_0`, the accuracy setup). It checks every tensor against the BF16 weights and aborts on a mismatch. For the faster setup with Step 4's 4-bit head cache, use `--embd q6_k` instead.

   ```bash
   python tools/rdna3-int4-quant/rotate_quantize_split.py qwen38-27b-rotq4-gptq.gguf \
     qwen38-27b-bf16.gguf --blocks gptq27b_g32.safetensors --embd q8_0
   ```

If the converter split the BF16 file into shards, list every shard in order in steps 5-7. Once step 7 succeeds, you can delete the download and the BF16 file.

## Step 4 (optional, 27B only): Build the IQ4_XS head cache

**Skip this step if you used `--embd q8_0` in Step 3** (the accuracy setup): the head cache is built from a 6-bit output layer, and the 8-bit one is more precise.

The fork stores the output layer a second time as IQ4_XS to cut decode memory traffic (head time 1.34 to 0.86 ms per token). The cache is made once from the Q6_K head in your INT4 GGUF.

Skipping it costs a few percent of decode speed and nothing else. For the 9B or 4B, skip this step; see [Using the 4B or 9B](#using-the-4b-or-9b).

```bash
c++ -O3 -fopenmp -Iggml/include -Iggml/src examples/rdna3-int4/quantize_head.cpp \
  -Lbuild-rdna3/bin -lggml-base -Wl,-rpath,"$PWD/build-rdna3/bin" -o build-rdna3/bin/quantize-head
OFFSET=$(python tools/rdna3-int4-quant/head_offset.py qwen38-27b-rotq4-gptq.gguf)
build-rdna3/bin/quantize-head qwen38-27b-rotq4-gptq.gguf "$OFFSET" 23 head_iq4_xs.bin
ls -l head_iq4_xs.bin   # expect 675430400 bytes
```

`head_offset.py` is new: the fork hardcoded the byte offset of its own file, and yours will differ. It also refuses a head that is not Q6_K or not 5120 x 248320. `23` is the IQ4_XS type id. The tool refuses to overwrite an existing output file.

The fork's published SHA-256 for this file only matches if your GGUF is byte-identical to theirs, which is unlikely; a different hash is expected.

## Step 5: Benchmark, check quality, serve

The launcher sets the fork's switches (fast prefill, four-row matvecs, head cache); the model loader turns the INT4 path on by itself, only for rotated INT4 files, so a standard GGUF started through the scripts runs normally. Point it at your files once per shell:

```bash
export INT4_BIN="$PWD/build-rdna3/bin"
export INT4_MODEL="$PWD/qwen38-27b-rotq4-gptq.gguf"
export INT4_HEAD="$PWD/head_iq4_xs.bin"   # optional; leave unset if you skipped Step 4
export LD_LIBRARY_PATH="$INT4_BIN:$LD_LIBRARY_PATH"
```

**Run every check at once.** `verify.sh` runs the kernel self-tests and every measurement below (speed, quality, the Q8 cache at 32k tokens), then starts a test server and asks it exact-quote and translation questions (Ancient Greek, Arabic, Hebrew; a wrong translation only warns). It takes about 40 minutes (`--quick`: about 15) and writes the results to `summary.md` in a new `int4-verify-<date>` folder; paste that file back when asking for help. If writing speed comes out low, run it again with `--switches` to time each speedup on its own. The sections below explain each measurement if you would rather run them by hand.

```bash
examples/rdna3-int4/verify.sh --wiki wiki.test.raw
```

**Speed.** Ignore each run's first, cold repetition.

```bash
examples/rdna3-int4/run.sh llama-bench -p 512,2048 -n 0 -r 5
examples/rdna3-int4/run.sh llama-bench -p 0 -n 128 -r 5
```

| Measure | Fork's result | Fine | Investigate |
|---|---|---|---|
| Prefill pp512, fast (tok/s) | 2,013 | 1,800+ | under 1,500 |
| Prefill pp2048, fast (tok/s) | 1,930 | 1,700+ | under 1,400 |
| Decode tg128 (tok/s) | 47.9-49.3 logged, 50.1 peak | 44+ | under 40 |

**Quality.** Use WikiText-2 `wiki.test.raw`, 24 chunks at context 512, as the paper did. Run both presets; `fast` should come out about 3% higher perplexity than `quality` (paper: +4.55% vs +1.27% over BF16). A gap far larger than that, or a perplexity above about 20, means something is wrong.

```bash
GGML_INT4_PREFILL=quality examples/rdna3-int4/run.sh llama-perplexity -f wiki.test.raw -c 512 --chunks 24
examples/rdna3-int4/run.sh llama-perplexity -f wiki.test.raw -c 512 --chunks 24
```

**Serve.** This starts an OpenAI-compatible server at `http://127.0.0.1:8080/v1`, model name `qwen3.8-27b-int4`, with the fork's default 64k F16 cache. That nearly fills the card (model about 15.5 GB plus 4 GB of cache); if it fails to start, use the Q8 setup in the next section.

```bash
examples/rdna3-int4/serve.sh
```

The launcher uses 12 CPU threads; add `-t <your core count>` at the end if your CPU differs. For chat quality, prefer the `quality` preset: set `GGML_INT4_PREFILL=quality` before `serve.sh`. Decode speed is the same in both presets; only prompt processing changes.

### Long conversations with a Q8 cache

The patch keeps the RDNA3 speedups with a Q8 cache. The prefill attention kernel reads Q8 directly, and for writing, llama.cpp added its own Q8 attention kernel for RDNA3 on Dec 14. A Q8 cache costs about 34 KB per token (F16: 64 KB), so it roughly doubles your context. It also speeds up decode at long context, because each new token re-reads the whole cache: at 100k tokens that is about 3.4 GB per token with Q8 versus 6.5 GB with F16.

Best-estimate context on 20 GB (model with the 8-bit output layer about 15.8 GB; the 6-bit layer with the head cache is about 0.3 GB smaller, because the cache overwrites that layer in place; about 0.65 GB left free for the driver):

| Setup | Free for context | Q8 context |
|---|---|---|
| Text only, GPU not driving a display | about 4.0 GB | about 115k tokens |
| Text only, GPU also drives your desktop | about 3.0 GB | about 85k tokens |
| With vision (mmproj about 0.9 GB) and desktop | about 2.1 GB | about 60k tokens |

Start the server for long chats and documents like this. `INT4_CKPT=8` keeps 8 recurrent-state checkpoints in system RAM (about 150 MB each), so a long chat is not re-read from the start when the server cannot reuse its cache.

```bash
INT4_KV=q8_0 INT4_CTX=98304 INT4_CKPT=8 GGML_INT4_PREFILL=quality \
  examples/rdna3-int4/serve.sh
```

If it runs out of memory at startup, lower `INT4_CTX` (for example 81920 or 65536). Add `--mmproj <file>` at the end for images. Expect decode near 48 tokens/s with a short conversation, dropping toward about 40 tokens/s as the context fills past 100k.

Check the Q8 kernels on your card. The first command measures speed at an empty context and at 32k tokens of history; the second repeats it with the new Q8 prefill kernel off, which shows what it buys you.

```bash
examples/rdna3-int4/run.sh llama-bench -ctk q8_0 -ctv q8_0 -fa 1 -p 512 -n 128 -d 0,32768 -r 3
GGML_FA_RDNA3_Q8=0 examples/rdna3-int4/run.sh llama-bench -ctk q8_0 -ctv q8_0 -fa 1 -p 512 -n 128 -d 0,32768 -r 3
```

Finally, confirm the Q8 cache does not hurt quality: run the quality perplexity command from above again with `-ctk q8_0 -ctv q8_0` added. It should land within about 0.5% of the F16 result.

## Settings for accurate document work

For faithful quoting and facts from documents, use the `quality` preset, keep every document inside the context, and keep the temperature low. Speculative decoding is off by default, in both of its forms: n-gram (no extra file) and MTP (a separate draft file). Either is an option for faster writing; see below.

| Setting | Recommended | Why |
|---|---|---|
| `GGML_INT4_PREFILL` | `quality` | Documents are read in prompt processing, where `fast` uses coarser 4-bit math (27B: +1.27% vs +4.55% perplexity over full precision). Writing speed is the same. |
| `INT4_CTX` | Larger than document plus conversation | Text past the limit is invisible to the model, which may still answer confidently. Give long texts in sections. |
| Temperature | Low for document questions; the model card's default for open discussion | Less randomness keeps answers closer to the source text. |
| `INT4_KV` | `q8_0`; `f16` to rule the cache out on short documents | Q8 is close to lossless (expected within about 0.5% of F16). |
| `INT4_HEAD` | Leave unset; build with --embd q8_0 (Step 3) | An 8-bit output layer is close to lossless for rare scripts and exact wording. It uses about 0.3 GB more VRAM than the 6-bit layer with the head cache and costs about 4% of decode speed. |
| Speculative decoding | Off (the default); `--spec-type ngram-simple` is the simplest option | It guesses from earlier text, so it mainly speeds up quoting. The full model checks every guess. Pair it with the quality preset: under fast, long guesses are checked with 4-bit math. |
| Calibration (Step 3) | 512 × 2,048 samples, --act-order --sequential; the multilingual mix if you read other languages | Long samples protect long-document reading; the mix also protects reading in languages other than English. |

Example launch for document work:

```bash
INT4_KV=q8_0 INT4_CTX=98304 INT4_CKPT=8 GGML_INT4_PREFILL=quality \
  examples/rdna3-int4/serve.sh
```

To add n-gram drafting, put `--spec-type ngram-simple` at the end of that command.

**MTP drafting (optional, off by default, not yet run on a GPU).** The INT4 file has no MTP layer, but llama.cpp can take one from a separate, ordinary file. The model guesses two tokens ahead and checks them in one pass; the INT4 kernel reads the weights once for the whole check. The full model still decides every token. On an NVIDIA card, with an ordinary 4-bit 27B, MTP [was measured](https://computingforgeeks.com/qwen4-vs-qwen3-8-27b/) at 82 instead of 47 tokens/s on prose. The gain on this setup is unknown.

To turn it on, set `INT4_MTP` to the draft file; leave it unset to turn it off:

```bash
hf download ggml-org/Qwen3.8-27B-GGUF mtp-Qwen3.8-27B-Q4_0.gguf --local-dir .
INT4_MTP="$PWD/mtp-Qwen3.8-27B-Q4_0.gguf" INT4_KV=q8_0 INT4_CTX=65536 INT4_CKPT=8 GGML_INT4_PREFILL=quality \
  examples/rdna3-int4/serve.sh
```

The file is 1.7 GB, so it costs context: very roughly 30,000-50,000 tokens. It needs the Dec 16 fix that marks rotated weights per file; before it, the draft file's Q4_0 weights were mistaken for rotated ones.

No setting makes a model fully reliable at citing: any model can paraphrase while calling it a quote, or misattribute a line. Ask for word-for-word quotes with their location in the document, so each one is quick to check.

## Using the 4B or 9B

Sachin Mahesh's fork began with Qwen3.5-4B and Qwen3.5-9B before reaching the 27B, and this port keeps their kernel tuning. The steps are the same, with smaller files and much higher speed. He measured both on an RX 7900 XT with his earlier builds; on this version they should work but haven't been run yet. They know and reason less than the 27B, so they suit lighter work, or a quick first test of the whole setup before the 27B's overnight calibration.

| | Qwen3.5-4B | Qwen3.5-9B | Qwen3.8-27B |
|---|---:|---:|---:|
| Prompt reading (fast preset) | ~11,000 tok/s | ~6,600 tok/s | ~2,000 tok/s |
| Writing | ~200 tok/s | ~126 tok/s | ~48 tok/s |
| Model in VRAM | ~3.4 GB | ~5.5 GB | ~15.9 GB |
| Quality cost, quality preset | +1.9% perplexity | +1.3% | +1.3% |
| Q8 cache per token | ~17 KB | ~17 KB | ~34 KB |
| Context on a 20 GB card | all 262,144 tokens | all 262,144 tokens | ~85-115k tokens |
| Free disk needed | ~25 GB | ~50 GB | ~140 GB |
| RAM for the GPTQ step | 16 GB | 24 GB | 32 GB |

What changes:

- **Preflight:** add the size, `examples/rdna3-int4/preflight.sh --size 9b` (or `4b`), so it checks the right file names, disk and RAM.
- **Step 3:** the same commands and calibration options, with the model's own names (below). Keep `--embd q8_0`. The 4B uses one word table for both reading and writing ("tied embeddings"), so that option covers both; nothing else changes.
- **Step 4:** skip it; the head cache is for the 27B only.
- **Step 5:** point `INT4_MODEL` at the new file, leave `INT4_HEAD` unset, and set `INT4_ALIAS` to the name the server should report. Both models fit their full context on a 20 GB card. `verify.sh` recognises the model from the file and uses its own speed targets.
- **Other RDNA3 cards:** on an RX 7600/7700/7800, build with `-DAMDGPU_TARGETS=gfx1101` (or `gfx1102`; preflight tells you which). That's untested; the 9B fits a 12 GB card comfortably.

For the 9B (for the 4B, change `9b`/`9B` to `4b`/`4B` throughout):

```bash
examples/rdna3-int4/preflight.sh --size 9b
huggingface-cli download Qwen/Qwen3.5-9B --local-dir qwen35-9b
GGUF_NO_SHARED_INPUT_MERGE=1 python convert_hf_to_gguf.py qwen35-9b \
  --outtype bf16 --no-mtp --outfile qwen35-9b-bf16.gguf
python tools/rdna3-int4-quant/gptq_layerwise.py --gguf qwen35-9b-bf16.gguf \
  --hf qwen35-9b --calib-text wiki.train.raw --validate 4
CALIB=wiki.train.raw   # or calib_mix.txt for the multilingual mix
python tools/rdna3-int4-quant/gptq_layerwise.py --gguf qwen35-9b-bf16.gguf \
  --hf qwen35-9b --calib-text $CALIB --group 32 \
  --calib 512 --ctx 2048 --bs 4 --act-order --sequential \
  --out gptq9b_g32.safetensors
python tools/rdna3-int4-quant/rotate_quantize_split.py qwen35-9b-rotq4-gptq.gguf \
  qwen35-9b-bf16.gguf --blocks gptq9b_g32.safetensors --embd q8_0

export INT4_MODEL="$PWD/qwen35-9b-rotq4-gptq.gguf"; unset INT4_HEAD
examples/rdna3-int4/verify.sh --wiki wiki.test.raw
INT4_ALIAS=qwen3.5-9b-int4 INT4_KV=q8_0 INT4_CTX=262144 INT4_CKPT=8 GGML_INT4_PREFILL=quality \
  examples/rdna3-int4/serve.sh
```

The same calibration file, English `wiki.train.raw` or the multilingual `calib_mix.txt`, works for all three models.

## Troubleshooting and switches

Most problems trace to one fused kernel, and each can be turned off with an environment variable. Set one to `0` in front of `run.sh` to compare.

| Symptom | Likely cause | What to do |
|---|---|---|
| Build error on `__amdgpu_buffer_rsrc_t` or `raw_buffer_load` | Compiler too old | Upgrade ROCm (LLVM 19 or newer) |
| `test-backend-ops` FAIL | A kernel computes wrong results | Note the op and its shape; do not use the build |
| Decode well under 40 tok/s | A fusion no longer matches upstream's newer Qwen graph | Run the switch table below one at a time; a switch that changes nothing points at the fusion that stopped firing |
| Wrong or garbage text, normal perplexity in `quality` | Fast preset's 4-bit activations | Use `GGML_INT4_PREFILL=quality` |
| Garbage text in both presets | Model file or a fusion | Re-run the Step 3 sanity check (--validate 4); then try `GGML_CUDA_DISABLE_FUSION=1` |
| Crash: "fusion not supported by INT4 matvec" | Upstream tried a fusion the INT4 path cannot do | Report it with the model; this guard was added in the port |

| Switch (set to 0 to disable) | What it controls |
|---|---|
| `GGML_FA_RDNA3` | RDNA3 WMMA flash attention for prefill (F16 and Q8 caches) |
| `GGML_FA_RDNA3_Q8` | Only the Q8 cache support in the RDNA3 prefill attention; F16 caches are unaffected |
| `GGML_GDN_CHUNK` | The fork's chunked gated-delta-net for prefill. Off, the 7900 XT falls back to upstream's token-by-token kernel and prefill gets much slower |
| `GGML_MM_SKINNY` | One-kernel matmul for the small bf16 GDN alpha/beta projections in prefill |
| `GGML_MV_ROT` | Activation rotation inside the decode matvec of the output projections (`ffn_down`, `ssm_out`, `attn_output`) |
| `GGML_MV_GATE` | Attention output gate applied inside the decode matvec |
| `GGML_MV_HNORM` | GDN output norm applied inside the `ssm_out` decode matvec |

`GGML_GDN_CHUNK=0` is a diagnostic, not a comparison: upstream added its own chunked gated-delta-net since August, but enables it only on RDNA3.5, CDNA and recent NVIDIA GPUs, so on a 7900 XT the switch falls back to the slow token-by-token kernel.

## What changed versus the original fork

The fork branched from llama.cpp on Aug 3, 2026; this version sits on llama.cpp of Dec 15, 2026, about 4.5 months later. Upstream now does several of the fork's speedups itself, so the port keeps only what upstream still lacks, and the newer base brings upstream's Q8 attention kernel for RDNA3, faster model loading on ROCm, leaner long-conversation checkpoints and the fix for a compiler crash with LLVM 21.

| Area | Change | Why |
|---|---|---|
| Attention prep | Left to upstream: the fork's one-launch q/k norm, RoPE and cache write is removed | Upstream fuses norm, RoPE and the cache write itself, Qwen's interleaved RoPE included |
| GDN convolution | Left to upstream: the fork's conv-cluster fusion is removed | Upstream fuses the conv-state update, convolution and SiLU into one kernel |
| GDN decode | Left to upstream: the fork's decode kernel, with its q/k norm, gate and state-row folds, is removed | Upstream's kernel now does the q/k norms and gate math itself and reads the state in place |
| Residual add in decode | Left to upstream: the fork's matvec + residual add fusion is removed | Upstream fuses it and the call lands in the INT4 matvec |
| Input uploads | Left to upstream: the fork's batched uploads (`GGML_CUDA_BATCH_INPUTS`) are removed | Upstream copies small inputs asynchronously since Nov 25 |
| Tests | Left to upstream: the fork's extra gated-delta-net tests are removed | Upstream's tests now cover 128-wide heads and long prompts |
| Left out for now | Conv inside the qkv matvec, z projection sharing the qkv launch, alpha/beta projections inside the GDN kernel, q/k/v projections in one launch, decode attention combine in the tile kernel | Each was built on a fork fusion that upstream replaced, so it would need new kernel work. About 270 extra launches per token, an estimated 3-4% of decode speed |
| INT4 matmul entry | Moved into upstream's new matmul file; the fused gate/up paths stay guarded | Upstream split its main GPU file |
| Pre-converted activations | Rotated INT4 weights never read upstream's new q8_1 rows from the norm kernel | Those rows are not rotated, so they would give wrong output |
| INT4 fusion lifetimes | The INT4 decode fusions register their inputs with upstream's new allocation-dependency hook | The allocator could otherwise place an output on top of an input the kernel still reads |
| Gated-delta-net prefill | The fork's chunked kernel also runs with speculative-decoding replay (it replays the pending tokens first, as upstream's own chunked kernel does), steps aside where upstream's chunked kernel runs, and writes the right place for several sequences longer than 1,024 tokens | Speculative decoding with a draft model or MTP turns replay on (n-gram drafting does not); the old layout would have mixed up outputs only when one batch held several sequences of more than 1,024 tokens each, which needs a batch size above 2,048 |
| Skinny matmul | Kept for prefill only | Decode uses upstream's bf16 matvec, which does the same |
| Flash attention | RDNA3 kernel steps aside for upstream's sparse-attention input | It does not support that input |
| INT4 matvec | Asserts on fusions it cannot do (clamped GLU, shared experts, other GLU types) | Fails loudly instead of computing wrong results |
| Converter | Added `GGUF_NO_SHARED_INPUT_MERGE=1` | Upstream merges qkv/gate and beta/alpha tensors by default |
| Quantization tools | Removed the author's hardcoded paths; layer counts read from the GGUF | They pointed at `/mnt/data/...` and assumed 64 layers |
| Head cache | Added `head_offset.py` | The fork hardcoded its own file's byte offset |
| Q8 cache, prefill | RDNA3 attention kernel decodes Q8 K/V to F16 as each tile loads | The fork's kernel was F16-only; long documents fell back to upstream, which converts the whole cache every batch |
| Calibration | Samples spread over the whole text file; mix_calib.py interleaves languages, finds paragraphs in WikiText and one-sentence-per-line files, caps paragraph length and normalizes to NFC. The mix is optional; English WikiText stays the default, as in the fork | The script used only the first 65k tokens, so a multilingual file would calibrate on one language |
| Calibration for translation | Optional: make_pairs.py (original + English paragraphs from parallel text); mix_calib.py --weight for a bigger English share, interleaved evenly | When the job is translating into English, calibration should see that pattern |
| GPTQ calibration | --act-order and --sequential options; large calibration sets kept in system RAM; a clear message when the text is too short | Standard GPTQ refinements the script lacked; 512 x 2,048 samples (about 10 GiB) do not fit in VRAM. Off by default, so the original recipe is reproduced bit for bit |
| Server launcher | INT4_KV, INT4_CTX, INT4_CKPT and INT4_ALIAS settings | Cache type, context, checkpoints and model name were hardcoded |

This port is not submitted to upstream llama.cpp. Its rules allow AI-generated code, but the person submitting it must answer for every line and report measured results, and this port has not yet run on a GPU. It is published here for people who want to try it on their own hardware.
