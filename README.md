# LLM-inference-engine-optimisation

## Created by Prakalpa

## I wanted to understand why LLM inference is slow and what actually fixes it, so I took a small open model, measured it, and sped it up one change at a time. Every number below is something I measured myself on the Tesla T4 GPU on Colab.

## Setup used for every number below

- GPU: Tesla T4 (Google Colab)
- torch 2.14.1+cu130, transformers 5.24.1, Python 3.13
- Model: `openai-community/gpt2`, fp32 unless stated
- Timing: warm-up run, then CUDA events, median of 5 runs (min/max in the CSVs)
- Colab's GPU is shared and speeds drift between sessions, so every comparison that matters was re-run interleaved in one session.

## What's done so far

1. Wrote a generation loop with no KV cache (recomputes the whole sequence at every step).
2. Wrote a KV-cache loop that feeds in only the newest token and reuses saved keys and values.
3. Checked correctness: both loops produce identical tokens, and match Hugging Face `generate()` at 128 tokens. Cached and uncached also match at 900 output tokens and with a 500-token prompt.
4. Benchmarked speed and memory across output lengths and prompt lengths.
5. Tested fp16 against fp32.

## Results: KV cache

Time per generated token (ms), 6-token prompt:

| Output tokens | Uncached | KV cache (mine) | HF `generate()` | Cache speedup |
|---|---|---|---|---|
| 20 | 8.42 | 8.06 | 9.27 | 1.05x (inside noise) |
| 64 | 9.31 | 8.33 | 9.34 | 1.12x |
| 128 | 9.72 | 8.10 | 8.95 | 1.20x |
| 256 | 14.49 | 8.04 | n/a | 1.80x |
| 512 | 25.37 | 8.62 | n/a | 2.94x |
| 900 | 42.54 | 9.05 | n/a | 4.70x |

With a 500-token prompt:

| Output tokens | Uncached | KV cache | Speedup |
|---|---|---|---|
| 64 | 48.10 | 8.21 | 5.86x |
| 256 | 56.05 | 8.29 | 6.76x |

![ms per token vs length](results/ms_per_token_vs_length.png)

What I noticed:
- Cached time per token stays near 8-9 ms at every length. Uncached time keeps growing because each step reprocesses everything. A long prompt is where the cache helps most, since the uncached loop re-reads the whole prompt every step.
- My bare greedy loop ran about 10-13% faster than `generate()` at 20-128 tokens. I think that's because `generate()` does extra bookkeeping (stopping criteria, logits processors, support for sampling and beam search), but I haven't profiled it, so treat that as a guess.
- The 1.05x at 20 tokens is within run-to-run noise.

## Results: memory

- **Cache size matches the maths.** GPT-2 small stores 2 (K and V) x 12 layers x 768 x 4 bytes, about 0.07 MiB per token. Predicted vs measured extra peak memory: 18.4 vs 19.3 MiB at 262 tokens, and 63.7 vs 66.9 MiB at 906 tokens. At 518 tokens I predicted 36.4 and measured 47.2 MiB (about 30% higher), which I haven't explained.
- **A bug in my own baseline.** My first uncached loop held two logits tensors alive at once. Adding `del outputs` before the next step cut peak memory from 100.7 to 50.8 MiB at 256 tokens, with identical output and similar speed (median 3,640 ms before, 3,829 ms after, ranges overlap).
- **The cache does not save memory.** It stores extra data. The uncached loop uses more here only because it computes logits for every position at each step.

## Results: fp16 vs fp32 (batch size 1, cached loop)

| Output tokens | fp32 ms/token | fp16 ms/token |
|---|---|---|
| 128 | 8.23 | 8.32 |
| 512 | 8.18 | 8.70 |

- fp16 halved the weights exactly (474.7 to 237.4 MiB) and produced identical tokens to fp32 at 128 and 512 output tokens (one prompt, so I wouldn't generalise).
- It gave no speedup at batch size 1. That fits a loop limited by kernel launches and Python overhead and not by reading weights, but I haven't confirmed that with the profiler yet.
- An earlier fp16 run looked 70% slower (13.7 ms/token). That was a slow-GPU period, and re-running both interleaved removed it.

## Still to do

- [ ] Batching (throughput vs batch size, and where it stops scaling)
- [ ] Profile with PyTorch Profiler to test the overhead-bound explanation
- [ ] Quantization (int8/4-bit): speed, memory and quality (perplexity)
- [ ] Serve behind FastAPI in Docker and load-test (p50/p99 latency)
- [ ] Optional: one custom Triton kernel

## What I wrote and what I didn't

- **Written by me:** the uncached and cached generation loops, the benchmark harness, the memory experiments.
- **Existing libraries:** PyTorch, Hugging Face Transformers (model weights, tokenizer, `generate()` as a reference), pandas, matplotlib.
- **AI assistance:** [say what you actually used it for, e.g. "I used Claude to review my benchmark method and explain results; I wrote and can explain the cache and the loops"].

## Limitations

- One small model, one GPU, one prompt for most runs, and a shared Colab GPU with noisy timing.
- Greedy decoding only. Token matches under fp16 might not hold for sampling or other prompts.
- Long-run tests stop at 900 tokens because GPT-2 supports 1,024 positions.
- Memory figures are PyTorch allocator peaks (`max_memory_allocated`), not total GPU usage.

## Reproduce

Open `notebooks/01_kv_cache_baseline.ipynb` in Google Colab with a GPU runtime. Raw numbers are in `results/`, and exact versions are in `results/environment.txt`.

```bash
pip install -r requirements.txt
```

## Repo layout

```
notebooks/   Colab notebooks
results/     CSVs, plots, environment.txt
requirements.txt
```

## References

- Karpathy, "Let's build GPT" and nanoGPT
- Hugging Face Transformers documentation

