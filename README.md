# bareback

A fast local LLM server for one NVIDIA Blackwell GPU on Windows. It speaks the OpenAI Chat Completions API, so most chat apps and the OpenAI client libraries work with it unchanged.

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/junioroo/bareback/blob/main/LICENSE)

It runs one of three models:

| Model | Name in requests | What to download |
| --- | --- | --- |
| Qwen4-35B-A3B (default) | `qwen4-35b-a3b` | Both `AD-IQ4_XS` shards of `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` |
| Muse Glimmer 1.5 30B (text only) | `muse-glimmer-1.5-30b` | `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf` from `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` |
| NemoChonk Nano 95B-A7B | `nemochonk-nano-95b-a7b` | The `IQ2_M` or `MXFP4_MOE` folder of `AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` |

Other models and quantizations do not load.

## Requirements

- Windows x64 and an NVIDIA GPU of compute capability 12.0 (RTX 50 series or RTX PRO Blackwell) with a current driver. The models use most of a 32 GB card.
- Qwen4 also reads a 12.8 GB table into system RAM at start (skip this with `--light`).
- To build: Rust (MSVC toolchain) and the Windows SDK. No CUDA Toolkit is needed.

## 1. Build

Get NVIDIA's compiler library once: extract [NVRTC 13.0.88 for Windows](https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/windows-x86_64/cuda_nvrtc-windows-x86_64-13.0.88-archive.zip) into `local\nvrtc`, keeping the archive's top folder. The result is `local\nvrtc\cuda_nvrtc-windows-x86_64-13.0.88-archive\bin\x64`.

```powershell
cargo build --release --locked
```

The program is `target\release\bareback.exe`. Rebuild if you move the project folder.

## 2. Download a model

With the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) (`pip install -U huggingface_hub`):

```powershell
hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf
```

```powershell
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF --include "*AD-IQ4_XS*"
```

```powershell
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M/*"
```

Optional draft models make replies faster (see [Speed](#speed)):

```powershell
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
```

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf
```

The server never downloads anything itself. To find where the files landed:

```powershell
Get-ChildItem -Recurse "$env:USERPROFILE\.cache\huggingface\hub" -Filter *.gguf | Select-Object FullName
```

## 3. Start the server

Give the model file with `--model`. For multi-shard models (Qwen4, NemoChonk `MXFP4_MOE`), give the first shard (`...-00001-of-00002.gguf`); the remaining shards must sit beside it.

```powershell
.\target\release\bareback.exe --model "C:\path\to\Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
```

Wait for `Ready on http://127.0.0.1:8080/v1`. Stop with Ctrl+C, which frees the GPU memory. Run one model at a time.

Without `--model` the server looks for Qwen4 in one specific Hugging Face snapshot folder. If you downloaded a newer snapshot, pass `--model`.

| Option | Effect |
| --- | --- |
| `--model PATH` | The GGUF file to load. The model type is read from the file. |
| `--port N` | Port to listen on (default 8080). |
| `--draft PATH` | Draft model, if it is not in the Hugging Face cache. For Muse, the drafter's folder. |
| `--spec MODE` | How replies are sped up: `auto` (default), `none`, `ngram-mod`, `draft-dflash2`, and for Qwen4 also `draft-mtp` and `hybrid`. NemoChonk takes only `auto` or `none`. |
| `--light` | Qwen4: skip reading the 12.8 GB table into RAM. Starts faster; the first replies are slower. |
| `--inspect` | Print the model file's metadata and exit. |

## 4. Send a request

The server listens on `http://127.0.0.1:8080/v1`, only on this computer, without authentication. Clients that insist on an API key accept any text, such as `local`. Set `model` to the name of the running model from the table above.

PowerShell:

```powershell
$body = @{
    model = 'muse-glimmer-1.5-30b'
    messages = @(@{ role = 'user'; content = 'What is the capital of France?' })
} | ConvertTo-Json -Depth 5

$result = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/v1/chat/completions' -ContentType 'application/json' -Body $body
$result.choices[0].message.content
```

Python, with streaming:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local", timeout=7200)
stream = client.chat.completions.create(
    model="muse-glimmer-1.5-30b",
    messages=[{"role": "user", "content": "Write a haiku about GPUs."}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta if chunk.choices else None
    if delta and getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if delta and delta.content:
        print(delta.content, end="", flush=True)
```

Endpoints: `POST /v1/chat/completions`, `GET /v1/models`, `GET /v1/models/{name}`, `GET /health`.

## What requests support

- **Messages:** system, developer, user, assistant and tool messages, as text. Send the whole conversation each time. Images, audio and the Responses API are not supported.
- **Reply length:** `max_tokens` or `max_completion_tokens`. Without one, a reply that reasons may use the rest of the context, a reply with tools or JSON output stops at 4,096 tokens, and plain text at 256.
- **Sampling:** greedy unless `temperature` is above 0, then `top_k` 20 and `top_p` 0.95 by default. `seed` and up to four `stop` strings work.
- **Reasoning:** `reasoning_effort` is `none`, `low`, `medium`, `high`, `xhigh` or `max`. Qwen4 and NemoChonk reason only when asked. Muse always reasons; the effort sets how hard (default: the most). The reasoning arrives in `reasoning_content`, apart from `content`.
- **Tools and JSON:** OpenAI function tools, `tool_choice`, and `response_format` with `json_object` or `json_schema`. Output is forced to match the schema.
- **Streaming:** `stream: true`, with `stream_options.include_usage`. The last event carries llama-server style `timings`.
- **Prompt cache:** a request that repeats an earlier prompt reuses its work. `usage.prompt_tokens_details.cached_tokens` shows how much.

Details and examples: [docs/advanced.md](docs/advanced.md).

## Speed

Replies are sped up by guessing several tokens ahead and checking them in one pass (`--spec auto`):

- Text that repeats earlier text, such as code being edited, is guessed from the conversation itself.
- Other text uses a small draft model if one was downloaded: the Muse drafter, or the Qwen4 DFlash2 file. The server finds the Muse drafter anywhere in the Hugging Face cache, and the Qwen4 file only in the snapshot folder it expects. Otherwise pass `--draft`.

Qwen4 also serves up to eight overlapping requests together. The others serve one request at a time and queue the rest.

The server log shows prompt and reply speed for each request. To compare with llama.cpp on your own machine, see [Compare with llama.cpp](docs/development.md#compare-with-llamacpp).

## Benchmarks

bareback against llama.cpp's `llama-server` (Unsloth build 13171), measured on 2026-12-19 on one RTX PRO 4500 Blackwell (32 GB), one server at a time, same GGUF files. Requests are greedy, with the prompt cache off. Each figure is the median of three runs, in tokens per second. Higher is better.

"Reply" rows count tokens written per second after the prompt is read. "Long prompt" is a 6,500-token text to summarize; its last row is reply tokens over the whole request time, as an app sees it.

### Muse Glimmer 1.5 30B

| Test | llama.cpp | bareback | Faster |
| --- | ---: | ---: | --- |
| Reply: short answer | 53 | **110** | bareback 2.1x |
| Reply: story | 62 | **72** | bareback 1.2x |
| Reply: code rewrite | 58 | **155** | bareback 2.7x |
| Long prompt: reading | **1,851** | 1,163 | llama.cpp 1.6x |
| Long prompt: whole request | **50** | 30 | llama.cpp 1.7x |

### Qwen4-35B-A3B

| Test | llama.cpp | bareback | Faster |
| --- | ---: | ---: | --- |
| Reply: short answer | 127 | **192** | bareback 1.5x |
| Reply: story | 129 | **189** | bareback 1.5x |
| Reply: code rewrite | 228 | **241** | bareback 1.1x |
| Long prompt: reading | **4,662** | 2,661 | llama.cpp 1.8x |
| Long prompt: whole request | **65** | 53 | llama.cpp 1.2x |

### NemoChonk Nano 95B-A7B (`IQ2_M`)

| Test | llama.cpp | bareback | Faster |
| --- | ---: | ---: | --- |
| Reply: short answer | 58 | **95** | bareback 1.6x |
| Reply: story | 58 | **98** | bareback 1.7x |
| Reply: code rewrite | 49 | **89** | bareback 1.8x |
| Long prompt: reading | **1,604** | 84 | llama.cpp 19x |
| Long prompt: whole request | **26** | 2.4 | llama.cpp 11x |

### NemoChonk Nano 95B-A7B (`MXFP4_MOE`, 128k context)

Measured on 2026-12-20 on the same RTX PRO 4500 Blackwell (32 GB VRAM, 32 GB system RAM; 274/512 experts per layer in VRAM, 14.1 GiB pinned in RAM, 9 MoE layers streamed via mmap bounce, with saved `.experts` usage heatmap). Warm run, prompt cache off:

| Test | llama.cpp | bareback | Faster |
| --- | ---: | ---: | --- |
| Reply: short answer | 38 | **80** | bareback 2.1x |
| Reply: math & logic | 34 | **72** | bareback 2.1x |
| Reply: story | 38 | **76** | bareback 2.0x |
| Reply: code rewrite | 38 | **78** | bareback 2.1x |
| Reply: sampled (`temp=0.7, top_k=40`) | — | **80** | GPU top-k |

In short: bareback writes replies 1.1x to 2.7x faster, and llama.cpp reads long prompts 1.6x to 19x faster. With prompts of several thousand new tokens, llama.cpp finishes sooner. bareback reads NemoChonk prompts one token at a time, which is why that figure is so low.

Both servers used their speculation where available: n-gram on llama.cpp, n-gram plus the DFlash-2 drafter for Muse on bareback, and n-gram for Qwen4 on bareback (the DFlash2 file was not downloaded). NemoChonk ran without speculation on both. Muse always reasons on bareback, and llama-server ran Muse with its default reasoning setting; Qwen4 and NemoChonk ran without reasoning on both. The exact commands are in [docs/development.md](docs/development.md#compare-with-llamacpp). Run `tests/bench.py` to measure your own machine.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| HTTP 400 `use model ...` | Set `model` in the request to the name the error gives. |
| `finish_reason: "length"` | The reply hit its token limit. Raise `max_tokens`, or lower `reasoning_effort`. |
| Out of GPU memory at start | Close other GPU programs. Only one model fits at a time. |
| `Access is denied` when building | The server is still running from `target\release`. Stop it first. |
| Qwen4 starts slowly | It reads a 12.8 GB table into RAM. Use `--light` to skip that. |

## More

- [docs/advanced.md](docs/advanced.md): per-model notes, tools and JSON in depth, reasoning settings, speculation modes, parallel requests, tuning variables.
- [docs/development.md](docs/development.md): how it works inside, tests and benchmarks.
