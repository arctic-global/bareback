# Development

How the engine works inside, and how to build, test and benchmark it.

## Implementation

Rust parses GGUF v3 and the embedded GPT-style BPE vocabulary. It applies the checkpoint's text chat formatting directly. Startup streams weights in file order using two pinned 64 MiB buffers. CUDA events allow one to upload while the other fills. The model stays quantized in VRAM. Repacking changes the device layout only.

The second shard holds the 11.92 GiB per-layer embedding (PLE) table. Each token needs eight bigram and eight trigram rows of 80 bytes each. The engine memory-maps the shard and warms it in system RAM. With the default 160 MiB cache, VRAM holds up to 262,144 groups of eight rows. The CPU tracks exact n-gram keys and favors frequently reused entries. Each token needs a 24-byte descriptor plus 640 bytes per missing group. Without the cache, the packed input takes 1,288 bytes per token. CUDA unpacks the Q4_1 data on the GPU. The log reports lookup hits and logical payload size, which excludes bus overhead. This table supplies input features independently of n-gram speculative decoding.

NVIDIA NVRTC compiles the custom CUDA C++ kernels in `src/kernels.cu`, `src/parallel.cu`, `src/qsa.cu`, `src/draft.cu`, `src/mtp.cu`, `src/sample.cu`, `src/head.cu` and `src/streams.cu` at startup. The CUDA Driver API replays graphs for the 40 layers and output head. The kernels cover quantized matrix-vector products, four residual streams, n-gram injection, Gated DeltaNet, grouped-query attention, shared and routed experts and greedy token selection. The ten sparse attention layers map an FP16 KV cache on demand up to 5 GiB and about 320 MiB of pooled FP32 index keys. The indexer selects up to 512 complete groups of four plus the unfinished tail from the entire context. Prompt ingestion uses the largest enabled graph that fits. The engine groups expert work across all positions in each full batch. Tails use 2, 4, 8, 16 or 32 positions or a single step. DFlash2 uses a sliding K/V cache populated from five target layers. Native MTP pairs each known token with the preceding target residual and builds a separate attention history. Switching into or out of a mode that maintains MTP history invalidates prompt checkpoints. Switching strategies during a hybrid request preserves both histories. Very long prompts can take tens of minutes. During prompt ingestion, streaming requests receive SSE comment heartbeats roughly every 10 seconds. The `src/sample.cu` kernel applies parser masks and ranks up to 32 candidates on the GPU. Single steps copy 160 bytes of candidates at top-k 20. Unconstrained speculative blocks can select up to 32 ranked candidates per row on the GPU. In standard mode the sampler previews seeded draws from a copy of the RNG. The live RNG advances only for delivered sampling decisions. Near a numerical decision boundary, the sampler falls back to host selection before committing state. During sampled reasoning for JSON and tool requests, a block can use GPU acceptance if its predictions exclude the end-of-thinking token. A predicted boundary uses host selection so the parser can apply its mask starting at the first answer token. Structured answers retain per-token parser masks and host selection. Top-k values over 32 use CPU ranking.

A single step spends about a quarter of its time in small kernels that read no weights. During that time a second CUDA stream reads the next weights of the layer, in the order the layer uses them, so the large projections find part of their data in the cache. Nothing waits for these reads.

The greedy head has two stages. The first stage scores all 248,320 rows from a copy of the output matrix that keeps the high four bits of each weight, the block scales and one byte per block for the norm of the dropped bits. It gives each row an upper and a lower bound of its full logit (Cauchy-Schwarz per block). The second stage applies the full weights only to the rows whose upper bound reaches the best lower bound, so the selected token is always the token of the full head. On text, the second stage typically handles tens to thousands of rows. When the logits are nearly flat it can handle most rows, and that step is then slower than the full head. Sampling and multi-position verification use the full head.

Parallel streams add a batch of independent sequences to the same kernels. Each of the eight slots has its own recurrent state (63 MiB of Gated DeltaNet state), convolution history, pooled index keys and a 32,768-token partition of the attention cache. A table on the device names the slot of each position in a pass. Stream variants of the eight kernels that read or write sequence state (`src/streams.cu`) use that table to find their state. All other kernels are the multi-position verification kernels, unchanged. Passes of 1, 2, 4 and 8 streams are recorded as CUDA graphs. A pass with 3, 5, 6 or 7 streams adds idle slots, which compute a discarded token. Moving a request to a slot copies its state and attention rows on the device. The scheduler in `src/api/schedule.rs` gives each request a row of the pass, and `src/api/session.rs` holds the state of one request.

The combined DFlash2 graph uses pinned buffers and a CUDA host callback for the RAM-resident PLE table. Draft IDs return to the CPU, which fills a mapped input buffer. The GPU gathers cached rows and reads missing rows from that buffer. CUDA orders the callback between drafting and verification. The GPU then checks the accepted prefix and restores the recurrent state for eligible requests. Equal scores favor larger token IDs.

## Build and check

Rust MSVC, the Windows SDK and the NVIDIA driver are required. Use the existing project-local NVRTC directory. No system CUDA Toolkit is needed. For a fresh checkout, extract [NVIDIA NVRTC 13.0.88 for Windows](https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/windows-x86_64/cuda_nvrtc-windows-x86_64-13.0.88-archive.zip) under `local/nvrtc`, preserving the archive's top folder and `bin/x64` subdirectory. The verified ZIP SHA-256 is `8c50a52467826167e0dbe99936140c52d62272bfc5849fe2d6587d050c8c5d29`. Rebuild if you move the project because it resolves the compiler directory from the build path.

```powershell
cargo build --release --locked
cargo test --release --locked
cargo test --release --locked packed_q8_is_lossless -- --ignored
cargo test --release --locked sparse_boundary -- --ignored
# Set BAREBACK_TEST_MODEL to the first shard's absolute path before this test.
cargo test --release --locked full_graph_last_position -- --ignored
cargo test --release --locked mtp_rollback -- --ignored
cargo test --release --locked verify_trials -- --ignored --nocapture
# Set BAREBACK_TEST_DRAFT as well to exercise the DFlash2 graph in batch_parity.
cargo test --release --locked batch_parity -- --ignored --nocapture
cargo test --release --locked block_distribution -- --ignored --nocapture
cargo test --release --locked draft_head_comparison -- --ignored --nocapture
cargo test --release --locked prefill_matches_single_steps -- --ignored --nocapture
cargo test --release --locked quantized_accuracy -- --ignored --nocapture
cargo test --release --locked prompt_variants -- --ignored --nocapture
cargo test --release --locked matrix_cost -- --ignored --nocapture
cargo test --release --locked fast_head_matches_full -- --ignored --nocapture
cargo test --release --locked mixer_cost -- --ignored --nocapture
cargo test --release --locked attention_cost -- --ignored --nocapture
cargo test --release --locked greedy_text -- --ignored --nocapture
cargo test --release --locked streams_match_single -- --ignored --nocapture
cargo test --release --locked stream_text -- --ignored --nocapture
cargo test --release --locked stage_breakdown -- --ignored --nocapture
cargo test --release --locked compare_decode -- --ignored --nocapture
cargo clippy --release --all-targets --locked -- -D warnings
```

To compare batch sizes, set `BAREBACK_BATCH=512` and run `cargo test --release --locked wide_trials -- --ignored --nocapture` with the local test model paths. The test times identical inputs and checks prompt logits, optional draft proposals and the next step across all four widths.

`mixer_cost` and `attention_cost` time one residual mixer and one sparse attention layer at several batch sizes. `dense_cost` and `expert_cost` time the dense projections and the routed experts of a prompt pass on random activations, with the model's own weights, against the 16-position and eight-route kernels. Set `BAREBACK_BENCH_MIB` to limit the weights they load and `BAREBACK_BENCH_POOL` to draw routes from fewer experts. The routes are skewed as on real text: a few experts take 64 routes or more of 256 positions and most take under eight. `wide_dense_matches_narrow`, `tile_experts_match_wide` and `wide_mixers_match_narrow` require the wider kernels to return the same bits. `greedy_text` measures free-running greedy decoding of two text prompts and reports how many rows the second stage of the head handled. `streams_match_single` decodes five prompts as parallel streams, one of them above the sparse attention boundary, and requires the logits of every stream to equal those of single steps exactly, for passes of 1, 2, 4 and 8 streams and for passes with idle slots. `stream_text` measures passes of 1, 2, 4 and 8 streams on eight different questions. Set `BAREBACK_BENCH_CONTEXT` to choose the number of attention rows in `attention_cost` and the prompt length in `stage_breakdown` (for example 2304 to cross the sparse attention boundary).

Use `stage_breakdown` for uninstrumented graph timings followed by a per-kernel breakdown. Set `BAREBACK_TRACE_BATCH` to 128, 256 or 512 (no larger than `BAREBACK_BATCH`), with `BAREBACK_BENCH_CONTEXT` at least as large, to break down a wider prompt pass. Set `BAREBACK_BENCH_TEXT` to a text file to profile real text: it spreads routes over more experts than the default counting ids, and the expert kernels take about 40% longer. The breakdown serializes the streams and includes the overhead of the GPU timestamp markers. Use it to locate expensive operations. Use `compare_decode` to compare the two performance controls together on the same loaded model. It alternates five measured trials per path after warmup, checks exact outputs, and measures 768-token prefill, 96 fixed-input steps with top-20 ranking, and verification of eight positions without drafting. Both paths use the same warp reductions. These timings exclude HTTP, tokenization, grammar parsing and sampling draws. Set `BAREBACK_TEST_DRAFT` to include DFlash2 feature capture.

The GPU tests compare sparse selections to CPU sorting and run the model at the last four positions using a zero-filled prefix. They check cache addressing, not retrieval accuracy at 256K. `prefill_matches_single_steps` requires the 64-position prompt graph without Tensor Core tiles to reproduce single steps exactly. `quantized_accuracy` compares the int8-activation kernels with FP32 kernels in `src/reference.cu`, which test builds alone compile. On the test prompt the two agree on the most likely token at 90 of 91 positions with a mean KL divergence of 0.015. With `BAREBACK_FINE=0` they agree at 81 of 91 with a mean KL divergence of 0.084. Output is close to FP32 arithmetic but not identical.

To benchmark tool-enabled generation, run `.\tests\compare.ps1` in PowerShell 7.2 or later from this directory with the local release build and both checkpoints. It starts one server per mode on port 19439, sends a warmup and 18 synthetic high-thinking requests at temperature 1.05, and stops each server. The script compares output hashes across standard modes and reports total decoded tokens divided by total decode time, excluding first tokens. It records per-request CSV files and logs under `target`. Block sampling draws additional random numbers and is timed separately. Use `.\tests\compare.ps1 -Modes none,draft-mtp -Seeds 41` for a shorter comparison without the external draft.

To compare schedulers with 20 tools and temperature 0.9, use the following command. The `block` benchmark uses Auto, `hybrid-block` uses hybrid, and `dflash-block` forces DFlash2. These three names select block sampling only in the benchmark script. Change `-Tag` to keep distinct result files. Use `-MaxTokens` to change the 192-token cap.

```powershell
.\tests\compare.ps1 -Temperature 0.9 -Modes auto,hybrid,block,hybrid-block,dflash-block -Tag trial09
```

The optional [smoke test](tests/smoke.ps1) starts a temporary server on port 19437 with the release binary and local target model. It exercises greedy and sampled decoding, thinking, streaming, long prompts, JSON, function calls, cache isolation and overlapping requests, which must return the answers of the same requests alone. It uses DFlash2 when available. Run `.\tests\smoke.ps1 -Mtp` to include native MTP and hybrid, compare greedy and seeded completions with single-token decoding, and test prompt reuse above the sparse attention boundary. It requires a PowerShell environment that permits scripts. To test manually, use the API example in the README. It also checks that a stream stays silent until the prompt is read and ends with `timings`. Timing in the server log starts after tokenization and excludes model loading. Decode throughput counts every generated token over the time since the prompt was read, as `timings.predicted_per_second` does.

## Compare with llama.cpp

`tests/bench.py` (Python 3, no packages needed) sends the same four requests to any OpenAI-compatible server: a short answer, a story, a code rewrite and a summary of a 6,000-word prompt. Requests are greedy with `cache_prompt` off, so every prompt is read from scratch. It reads `timings` from each reply, which llama-server and bareback both return.

Run it from this folder against one server at a time, with the same model file and nothing else using the GPU:

```powershell
python tests/bench.py --url http://127.0.0.1:61815/v1 --label llama
python tests/bench.py --url http://127.0.0.1:8080/v1 --label bareback
python tests/bench.py --compare target/bench-llama.json target/bench-bareback.json
```

The last command prints three Markdown tables: prompt reading, reply speed, and whole request (reply tokens over the full request time, as a client sees it). Each figure is the median of three runs (`--runs`). Reasoning follows each server's default; pass `--reasoning-effort low` (or another level) to send the same setting to both.

The README tables were measured with these servers, each on its own, with the GPU otherwise idle:

| Model | llama-server options | bareback options |
| --- | --- | --- |
| Muse | `-ngl 999 -fa on -c 32768 -np 1 --spec-type ngram-mod` | `--model <gguf>` (drafter found in the Hugging Face cache) |
| Qwen4 | `-ngl 999 -fa on -c 32768 -np 1 --reasoning off --spec-type ngram-mod -ot per_layer_token_embd=CPU` | none (default model, no DFlash2 file) |
| NemoChonk | `-fa on -c 32768 -np 1 --reasoning off` (llama-server fits the 35 GB model itself) | `--model <gguf>` |

Prompt reading figures for prompts under a few hundred tokens are left out of the README: they are noisy on both servers, and bareback's NemoChonk timing for 25-token prompts is not plausible.
