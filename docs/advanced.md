# Advanced guide

Details behind the [README](../README.md): per-model notes, the API in depth, speculation, parallel requests and tuning variables.

## Per-model notes

The executable defaults to the existing AtomicChat snapshot under the current user's Hugging Face cache. Both GGUF shards must remain in place and unchanged while the engine runs. Use `--model "C:\path\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf"` if you move them. Use `--inspect` for metadata only. At startup the engine reads the whole 12.8 GB n-gram table of the second shard into RAM. Use `--light` to skip this: the engine then reads each n-gram row from disk the first time a token needs it, like llama.cpp's `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`. The first tokens that use a new row wait for the disk. Other checkpoints and quantizations are outside the tested configuration.

The engine also runs the AtomicChat NemoChonk-Nano-95B-A7B-Preview-Uncensored IQ2_M GGUF. Give its path with `--model` as shown in the README; the engine selects it from the file's architecture. The engine puts as many experts in VRAM as fit and keeps the others in pinned RAM. While it runs, it counts which experts each layer picks and saves the counts every 2,048 tokens to a file beside the model, with `.experts` added to its name. At the next start, the most-picked experts of each layer go to VRAM. Delete that file to return to the default placement. The engine reads one token per pass, without speculation or parallel streams. Tools and JSON schemas work as for Qwen4. Its context is 65,536 tokens. `reasoning_effort` maps `none`, `off` and `low` to the model's `low`, and `xhigh` or `max` to `max`.

The engine also runs the AtomicChat Muse-Glimmer-1.5-30B-Uncensored Q4_K_M GGUF, text only; the image projector file is not used. Give its path with `--model` as shown in the README. All of the model goes to VRAM, about 17 GB plus the context. The context is up to 262,144 tokens, less if the free VRAM at start holds fewer. Prompts are read 512 tokens per pass. Answers use speculation by default (`--spec auto`). Text that repeats earlier text, such as code being rewritten, is checked up to 32 tokens per pass (n-gram, `--spec ngram-mod`). Other text uses the DFlash-2 drafter `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` if it is in the Hugging Face cache; `--draft <folder>` gives another folder that holds its `config.json` and `model.safetensors`. The drafter guesses up to 15 tokens after each accepted one, and the model checks them in one pass. It needs about 2.5 GB more VRAM. `--spec draft-dflash2` uses only the drafter and fails at start without it. `--spec none` turns speculation off. There are no parallel streams. The model always reasons first. `reasoning_effort` sets its reasoning strength: `none`, `off` and `low` give 8, `medium` 32, `high` 256, and `xhigh` or `max` 512. Without `reasoning_effort` the strength is 512, the default of the model's template. Tools and JSON schemas work as for Qwen4.

## Function tools and structured output

Use OpenAI Chat Completions function tools. The client executes the function and sends the result in a subsequent request. The engine has no tool execution permissions or built-in functions.

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Look up the weather in Seattle."}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Look up current weather for a city.",
      "strict": true,
      "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
      }
    }
  }],
  "tool_choice": "auto",
  "parallel_tool_calls": false
}
```

- Choose `auto` (default), `none`, `required`, or `{"type":"function","function":{"name":"get_weather"}}`. Multiple calls are allowed by default.
- For `finish_reason: "tool_calls"`, read `choices[0].message.tool_calls`. Parse each function's `arguments` JSON string, check authorization in your application and run the approved functions. Append the assistant message unchanged and one `{"role":"tool","tool_call_id":"<returned id>","content":"<result>"}` per call. Include the original messages in the follow-up.
- SSE sends each validated call in an indexed `delta.tool_calls` event. The server holds a structured JSON response until validation succeeds, then sends it as one content event. Text and reasoning still stream incrementally.

For a structured answer, add the following field to the request.

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "recovery",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "action": {"type": "string", "enum": ["retry", "abort"]},
          "count": {"type": "integer"}
        },
        "required": ["action", "count"],
        "additionalProperties": false
      }
    }
  }
}
```

The simpler forms are `{"type":"json_object"}` and `{"type":"text"}`. Use object schemas with local references. The server applies a token mask through llguidance and validates the completed JSON locally, including function arguments. Constraints apply even when `strict` is omitted. Unsupported schema constructs can fail compilation with HTTP 400. Check for `finish_reason: "length"` before parsing. Incomplete calls and incomplete structured JSON are withheld when the generation budget runs out.

## Stream with thinking

This example uses the OpenAI Python client. The server still runs entirely in Rust and CUDA.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local", timeout=7200)
chunks = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Calculate 127 times 83 minus 59."}],
    reasoning_effort="low",
    max_completion_tokens=2048,
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in chunks:
    if not chunk.choices:
        print("\n", chunk.usage)
        continue
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

Thinking is opt-in. Omit the settings or set `reasoning_effort` to `none` or `off` to disable it. Use `low`, `high` or `xhigh` to enable it. The server rejects unsupported effort levels. Qwen4 can answer simple prompts directly even with thinking enabled.

The Qwen4 equivalent of `reasoning_effort="high"` is `extra_body={"chat_template_kwargs": {"enable_thinking": True}}` in the Python client. Raw JSON also accepts top-level `enable_thinking`. The three settings `enable_thinking`, `reasoning_effort` and `preserve_thinking` work at the top level or inside `chat_template_kwargs`. Conflicting settings produce HTTP 400. Previous assistant messages may contain `reasoning_content` or `reasoning`. Setting `preserve_thinking` to false omits reasoning before the most recent user message.

In ordinary responses, read `choices[0].message.reasoning_content` separately from `message.content`. SSE responses use `delta.reasoning_content` and `delta.content`. A stream ends with `[DONE]`. If requested, the last JSON event has empty choices and usage, including `completion_tokens_details.reasoning_tokens`. As llama-server does, a stream sends nothing, not even the response head, until the first token is ready, and its last JSON event carries a `timings` object with the same fields: `cache_n`, `prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms` and `predicted_per_second`. Ordinary responses carry `timings` too. A prompt that takes over ten seconds to read opens the stream early with a comment line, to keep the connection alive. If the model hits the token limit during reasoning, `finish_reason` is `length` and the final answer can be empty.

## Prompt batching and speculative generation

The default `--spec auto` looks for an exact n-gram match before trying DFlash2. Adaptive mode can try DFlash2 immediately on ordinary text or reasoning. In sampling mode, a miss pauses it for two single steps, or five if the draft is slower than single-token decoding. Two consecutive top choices with at least 80% probability can end that pause early.

DFlash2 proposes seven predictions per pass. The verifier starts at eight positions for greedy or four for sampling, then checks 2, 4 or 8 positions including the anchor. The n-gram verifier starts at 16 positions for a 12-token suffix and can grow to 32. A shorter suffix caps the width at eight. A full match expands the next window and two early misses shrink it. The engine also limits the window to fit the remaining budget. DFlash2 needs eight positions left in the model context for its proposal.

After six trial blocks the scheduler compares recent tokens per second, timing each complete block. It can continue without waiting for four single-step measurements when the trial averages at least 2.5 emitted tokens per block. A slower method can retry after 12 single steps. Long exact n-gram matches remain eligible. Explicit `draft-dflash2` bypasses the automatic speed and confidence gates. Check the log for verified widths, matches, emitted tokens per pass and throughput by method.

| `--spec` | Behavior |
| --- | --- |
| `none` | Use single-token generation with batched prompt processing. |
| `ngram-mod` | Match 12, 6 or 4 tokens against request history and propose up to 31 tokens. |
| `draft-dflash2` | Use the local Q8 DFlash2 checkpoint for seven predictions at a time. |
| `draft-mtp` | Use the target GGUF's native next-token prediction layer. Draft one or three tokens in sequence and verify two or four positions together. |
| `hybrid` | Load both drafts and choose between n-grams, DFlash2, native MTP and single steps during generation. |
| `auto` | Choose between ngram-mod, DFlash2 and single steps. Falls back to ngram-mod and single steps if DFlash2 is absent. |

The server looks for `MTP\dflash-Qwen4-35B-A3B-Q8_0.gguf` in the existing Unsloth snapshot `3260a77d6f04ad2a5b227b1915b6a1d148140fad`. Use `--draft "C:\path\dflash-Qwen4-35B-A3B-Q8_0.gguf"` to specify a different location. With `--spec none`, `--spec draft-mtp` or `--spec ngram-mod`, loading this file requires an explicit `--draft`. The server downloads nothing.

To let the scheduler use both models, start with the following command. Check for `Speculation Hybrid`, `DFlash2 loaded = true` and `Native MTP loaded = true` in the startup log.

```powershell
.\target\release\bareback.exe --spec hybrid
```

Hybrid checks exact suffixes first and usually starts neural drafting with DFlash2. It can try native MTP when DFlash2 has low yield, and periodically reevaluates both drafts using recent and request-wide throughput. If neither pays for the extra work, it can fall back to single-token decoding. Each request starts its own measurements. The log counts accepted predictions, proposed tokens, passes and throughput separately for each method. A short request can finish before a second method is useful.

Hybrid maintains both draft histories even when a different method supplies the current prediction. Compared with Auto, native weights and attention buffers add roughly 1.5 GiB of VRAM. This leaves less space for the on-demand target KV cache at long contexts. To keep Auto as the default and try individual requests, start with `--mtp` and send `"speculative":"hybrid"`. A server started with `--spec hybrid` also accepts all other speculation modes.

To use only native MTP, run the following command. It loads the Q8 prediction layer from `blk.40` in the first shard. It shares the target embeddings and vocabulary head and keeps its own attention cache and index buffers. The target verifies every proposed token with standard matching.

```powershell
.\target\release\bareback.exe --spec draft-mtp
```

For per-request comparisons start with `--mtp` alongside the default Auto mode, then send `"speculative":"draft-mtp"` or use `extra_body={"speculative":"draft-mtp"}` in the Python client. Loading both drafts requires extra VRAM. Auto continues to use DFlash2 and n-grams. The request field accepts the same modes as the CLI. A requested draft must already be loaded. All modes support positive temperatures, JSON Schema, function tools, streaming and opt-in thinking.

An eight-position pass scores one already selected token and seven predictions in parallel. When the first three predictions match and the fourth misses, the engine can emit those three and the target's correction. A complete match allows seven predictions and a bonus token. The number eight counts positions in one sequence.

With Auto, hybrid or DFlash2, an unseeded request defaults to probabilistic block verification when DFlash2 and GPU acceptance are available, temperature is positive, and `top_k` is 2 through 32. Pass `"rejection_sample_method":"standard"` for exact matching. Providing a seed selects standard matching unless you explicitly request `"rejection_sample_method":"block"`. Only DFlash2 passes use block sampling. MTP and n-grams always use standard matching. Block sampling uses extra random draws. In adaptive modes, scheduling can change with GPU load and affect seeded block output. Use standard verification for seeded comparisons.

The GPU samples conditional proposals over 16 draft candidates, evaluates cumulative probability ratios and draws a correction from the residual distribution. The target applies temperature, top-k and top-p. For structured requests the engine can use this method during reasoning and unrestricted text before an optional tool call. Draft proposals exclude the relevant boundary. The target can still select that boundary as a correction or bonus. Grammar-constrained tokens use standard matching.

With `"rejection_sample_method":"standard"`, each verification pass processes one already selected token and 1, 3, 7, 15 or 31 guesses. Only the matching prefix and the target model's next token reach the response. The engine restores the recurrent state for that prefix and overwrites rejected cache entries before reuse. Each output token is selected from the target distribution using the current grammar and sampling settings. In standard mode, preview draws leave the live RNG unchanged until each token is sampled. A mismatch discards unused rows. The log shows the selection method, thinking level, enabled constraints, single steps and matched draft tokens out of all proposed tokens. A block ending at a stop or length limit can leave unused guesses. Decode throughput uses actual completion tokens after the first.

## Parallel requests

The server runs on one thread and takes requests in arrival order. A request with no other request active uses the engine's own sequence, with prompt reuse and speculative decoding as described above.

When requests overlap, each one moves to a stream slot after its prompt and its current verified block. All open streams then advance together: one pass computes one token for every stream. Each request keeps its own sampling settings, seed, grammar, tools and thinking state. A stream pass uses the same kernels and the same arithmetic as a single step, so every request gets the tokens it would get alone with `"speculative":"none"`.

| Streams in a pass | Pass time | Total tokens per second |
| --- | --- | --- |
| 1 | 5.2 ms | 194 |
| 2 | 6.4 ms | 310 |
| 4 | 8.8 ms | 457 |
| 8 | 14.0 ms | 572 |

The table shows `stream_text` on the RTX PRO 4500 with eight different questions, greedy, after all prompts are read. With eight streams, each request decodes at about 71 tokens per second (194 alone without speculation), and the total is about three times that of one request. Different texts choose different experts, so a pass of eight unrelated streams reads more weights than a pass of eight positions of one text (11.1 ms when all eight streams hold the same text). Through the HTTP API, eight simultaneous requests of 200 to 600 tokens complete at about 440 to 450 tokens per second in total, because streams join and leave at different times and prompts are read one at a time.

Limits:

- A stream holds 32,768 tokens. A request whose prompt plus `max_tokens` is larger runs alone: it waits for the open streams to finish, and later requests wait for it.
- A request that has moved to a stream decodes one token per pass until it ends, also when the other requests end first. Speculative decoding applies only to a request that never overlapped another.
- Prompts are read one at a time in the engine's own sequence. Between the passes of a prompt, the open streams decode for about as long as the prompt pass took.
- With more than eight overlapping requests, the others wait in arrival order for a free slot.
- Attention cache for a stream is mapped on demand, 640 MiB for a full stream. Many long streams together with a long single request can exhaust VRAM. The request that needs the memory then fails with an error.
- The request log shows `shared=true` for a request that used a stream. Its decode rate is its own share of the passes.


## Prompt reuse and tuning variables

The server keeps up to five checkpoints for the latest prompt. It saves the exact prompt and up to four distinct 64-token boundaries near the first two messages, shared history and final full block. It restores the longest matching prefix and discards divergent states before processing new tokens. Switching into or out of native MTP clears these checkpoints. Each request starts with a fresh sampler, grammar and speculative history. Use `"cache_prompt":false` to clear checkpoints and measure a cold prompt. `usage.prompt_tokens_details.cached_tokens` counts reused tokens. Console prefill speed counts only newly evaluated tokens, so a full cache hit reports zero prefill throughput.

Set environment variables before starting the executable. Choose numeric values for `BAREBACK_BATCH` and `BAREBACK_PLE_CACHE_MIB`, a feature name for `BAREBACK_DRAFT_FEATURE`, and `1` or `0` for the switches.

| Variable | Default | Effect |
| --- | --- | --- |
| `BAREBACK_BATCH` | 256 | Largest prefill graph. Choose 64, 128, 256 or 512. The scratch arena uses about 544 MiB at 256 or 1,089 MiB at 512. Smaller graphs handle shorter tails. |
| `BAREBACK_PLE_CACHE_MIB` | 160 | VRAM for frequently used bigram and trigram embedding rows. Choose 0 to disable or up to 1024 MiB. This cache persists across requests independently of prompt checkpoints. |
| `BAREBACK_WIDE_MOE` | 1 | Group expert jobs across the entire prompt batch when expert MMA is enabled. Set to 0 for groups of 64 positions. |
| `BAREBACK_AUTO_BLOCK` | 1 | Enable probabilistic DFlash2 verification on eligible unseeded requests by default. Use 0 to default to standard matching. |
| `BAREBACK_DRAFT_FEATURE` | draft metadata, then `attn_mix` | Capture the 2,048-value input after attention mixing at layers 20, 24, 28, 32 and 36. Use `mean` to reproduce the previous four-stream average. |
| `BAREBACK_DRAFT_MMA` | 1 with MMA and repacking | Compute seven draft vocabulary projections using INT8 Tensor Cores. A separate tiled copy of the shared Q8 output weights costs about 515 MiB when repacking is on. Set to 0 for DP4A. |
| `BAREBACK_COMPACT_MOE` | 1 | For 2, 4 and 8 positions, combine top-eight routing with a queue of unique experts. Compute each expert's contributions in parallel and sum them in router order. Requires `BAREBACK_FAST_MOE`. |
| `BAREBACK_FUSE_ROUTER` | 1 | Launch the shared gate/up projections alongside router rows for batches up to eight. Requires `BAREBACK_FAST_MOE`. |
| `BAREBACK_WY32` | 1 with MMA and four-position chunking off | Process the recurrent prefill in chunks of 32 using compensated FP16 Tensor Core products and FP32 register state. Takes priority over `BAREBACK_CHUNKED` if both are explicitly enabled. |
| `BAREBACK_MIX_MMA` | follows `BAREBACK_MMA` | Use INT8 Tensor Cores for the residual mixer in full prompt batches. Split the down projection across warps and apply the up gates without storing the full projection. |
| `BAREBACK_GPU_ACCEPT` | 1 | Verify the prefix and restore recurrent state on the GPU for unconstrained greedy and top-k (1–32) speculative decoding. |
| `BAREBACK_FUSED_DRAFT` | 1 | Capture DFlash2, the RAM embedding lookup, and target verification as one CUDA graph per supported draft width. |
| `BAREBACK_PREFIX` | 1 | Reuse prompt checkpoints. Set to 0 to disable for the process. |
| `BAREBACK_FINE` | 1 | Quantize activations to two int8 planes (about 15 bits). `0` keeps one plane: faster and less accurate. |
| `BAREBACK_FAST_VERIFY` | 1 | Save the recurrent state during its first read at 2, 4 and 8 positions. With repacking and fast MoE, run the 64 gate rows and QKV projection in one grid. Set to 0 for the separate launches. |
| `BAREBACK_FAST_MOE` | 1 | Warp-level routing, specialized single-token expert projections, joint quantization, grouped down projection reuse and fused Q8 recurrent projections. |
| `BAREBACK_FAST_SAMPLE` | 1 | Capture the scalar head and top-k together, reuse unchanged unmasked parameters and skip ranking when a grammar mask permits exactly one token. |
| `BAREBACK_REPACK` | 1 | Reorder Q8_0 output, mixer, recurrent and attention projection tiles in VRAM at startup. This keeps the original weight bytes and scales and uses no on-disk conversion. |
| `BAREBACK_MOE_MMA` | follows `BAREBACK_MMA` | Use INT8 Tensor Cores for routed prompt expert projections. The wide path pads partial tiles and combines results in router order. |
| `BAREBACK_ADAPTIVE` | 1 | Adapt verification width to the recent number of consecutive matches and remaining completion budget. Set to 0 for fixed windows of up to 8 positions for DFlash2, 32 for n-grams and 4 for MTP. |
| `BAREBACK_MMA` | 1 | INT8 Tensor Core projections for large dense prefill matrices at 64, 128, 256 and 512 positions. |
| `BAREBACK_WIDE_DENSE` | 1 | Read each dense weight block once per 64 prompt positions, with the positions staged in shared memory. Set to 0 for tiles of 16 positions. Results do not change. |
| `BAREBACK_TILE_MOE` | 1 | In a prompt pass, read each routed expert's weights once per 64 of its routes. Set to 0 for jobs of eight routes. Results do not change. |
| `BAREBACK_WIDE_MIX` | 1 | From 128 prompt positions up, read the residual mixer's up weights once per 64 positions. Set to 0 for tiles of eight. Results do not change. |
| `BAREBACK_PARALLEL` | 1 | Compute convolution and gate coefficients in parallel across prompt positions. |
| `BAREBACK_OVERLAP` | 1 | Schedule the sparse indexer on a second CUDA stream alongside Q/K/V projections. |
| `BAREBACK_READ_AHEAD` | 1 | Load the weights that a layer reads next into the GPU cache from a second CUDA stream while small kernels run. Applies to passes of 1, 2 and 4 positions, and to the mixer matrices during prefill. Output does not change. |
| `BAREBACK_FAST_HEAD` | 1 | Two-stage output head for greedy single steps. Uses about 290 MiB of VRAM and requires `BAREBACK_REPACK`. Tokens do not change. |
| `BAREBACK_STREAMS` | 8 | Number of requests that can decode in the same pass: 1, 2, 4 or 8. Eight use about 820 MiB of VRAM for state, plus attention cache as the streams grow. Set to 1 to serve one request at a time. Tokens do not change. |
| `BAREBACK_CHUNKED` | 0 | Experimental four-position delta-rule chunks. Enables parallel gate preparation. |

Tensor Core projections and chunking can change rounding and generated text. Set `BAREBACK_WY32=0` to use the previous recurrence. Set `BAREBACK_MMA=0`, `BAREBACK_MOE_MMA=0`, `BAREBACK_MIX_MMA=0`, `BAREBACK_DRAFT_MMA=0`, `BAREBACK_WY32=0` and `BAREBACK_CHUNKED=0` for the original arithmetic. To isolate rounding from the new expert prefill path, set just `BAREBACK_MOE_MMA=0`. The verifier and single-token path use matching reductions.
